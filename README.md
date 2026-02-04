# DigitalTwinGenerator

POC for constructing a digital twin from a floorplan using a custom AI model.

- **Backend:** run `main.py`
- **Training:** run `net/train_att.py` (or `net/train.py`)
- **Inference:** run `net/test_att.py` (or `net/test.py`)

---

## Net Architecture Documentation

This document describes the neural network architecture in the `net/` folder: the **Multi-Task Floorplan Segmentation Model with Attention (MTFSM_ATT)**, its graph components (SCG and GCN), data loaders, loss, and training/testing pipelines.

---

### 1. Overview

The system performs **multi-task semantic segmentation** of floorplan images:

1. **WallNet** — pixel-wise segmentation of structural elements: background, wall, doorway, window (4 classes).
2. **RoomNet** — pixel-wise segmentation of functional spaces: background, apartment unit, hallway, elevator, stairwell, public amenity, balcony (7 classes). RoomNet uses a **Spatial Correlation Graph (SCG)** to build an adjacency over a grid of nodes, then refines node features with **Graph Convolutional Network (GCN)** layers before upsampling to a dense room mask.

The backbone is **ResNet-101** (optionally ImageNet-pretrained). Skip connections are enhanced with **Channel Attention Blocks (CAB)** that aggregate multi-scale encoder features (MACU-Net style). The decoder uses **Asymmetric Channel Blocks (ACB)** and transposed convolutions. Training uses **Adaptive Class Weight (ACW)** loss for both wall and room tasks.

**Main modules:**

| Module        | File          | Role                                      |
|---------------|---------------|-------------------------------------------|
| MTFSM_ATT     | `net/mtfsm_att.py` | Main model (encoder, CAB, WallNet, RoomNet) |
| SCG, GCN      | `net/scg_gcn.py`   | Graph construction and message passing    |
| Data loading  | `net/dataset.py`   | `FloorplanDataset` and label handling     |
| Loss          | `net/acw_loss.py`  | ACW loss for segmentation                 |
| Training      | `net/train_att.py` | Training loop, validation, checkpoints    |
| Testing       | `net/test_att.py`  | Inference and visualization               |

---

### 2. Main Network: MTFSM_ATT (`net/mtfsm_att.py`)

**MTFSM_ATT** is the top-level model. Constructor arguments include `wall_num_classes` (default 4), `room_num_classes` (default 7), `pretrained_encoder`, `scg_node_size` (default (32,32)), `dropout`, `enhance_diag` (diagonal enhancement in SCG), and `aux_pred` (whether to add SCG auxiliary prediction to room output).

#### 2.1 Encoder

- **Input:** RGB image, typically normalized with ImageNet mean/std for ResNet.
- **Stem:** `conv1` (7×7, stride 2), BN, ReLU, `maxpool` (3×3, stride 2) → feature map `x1`.
- **Stages:** ResNet-101 `layer1`–`layer4` produce `x2`, `x3`, `x4`, `x5` with channels **[64, 256, 512, 1024, 2048]** and progressively reduced spatial size.

All five encoder outputs `[x1, x2, x3, x4, x5]` are passed to the **multi-scale skip** branch.

#### 2.2 Multi-Scale Skip Connections: CAB

**Channel Attention Block (CAB)** aggregates encoder features from all scales and applies channel attention (CBAM-style).

- **Inputs:** List of feature maps `[x1, x2, x3, x4, x5]` and a `target_size` (H, W).
- **Steps:**
  1. Resize every feature to `target_size` via bilinear interpolation.
  2. Concatenate along channels and reduce with a 1×1 conv to `out_channels`.
  3. Channel attention: shared MLP on both global average- and max-pooled spatial descriptors; add and sigmoid; multiply with the reduced feature map.

Four CABs are used at different decoder stages:

- `cab1` → 1024 ch, target size of `x4`
- `cab2` → 512 ch, target size of `x3`
- `cab3` → 256 ch, target size of `x2`
- `cab4` → 64 ch, target size of `x1`

So at each decoder level, the skip is a **multi-scale, attention-weighted** combination of all encoder layers, not a single encoder layer.

#### 2.3 Decoder Building Block: ACB

**Asymmetric Channel Block (ACB)** is used in the decoder:

- `output = ReLU(BN(conv3×3(x) + conv1×3(x) + conv3×1(x)))`

It captures horizontal/vertical and full 3×3 context with fewer parameters than stacking multiple 3×3 convs.

#### 2.4 WallNet (Wall Decoder)

- Bottleneck `x5` (2048 ch) is upsampled (transposed conv 2×, stride 2), then concatenated with **CAB1** output (1024 ch) → 2048 ch → `dec1` (two ACBs) → 1024 ch.
- Same pattern for the next stages: upsample, concat with corresponding CAB, two ACBs. Channel counts: 1024→512, 512→256, 256→64.
- Final upsample and 1×1 conv produce **wall logits** with `wall_num_classes` channels. Logits are interpolated to the input spatial size if needed.

Output: **wall_out** — (N, wall_num_classes, H, W).

#### 2.5 RoomNet (Graph + Dense)

RoomNet turns the bottleneck `x5` into a **graph over a fixed grid**, then back to a dense room mask.

1. **SCG_block** (see Section 3.1):  
   - Pools `x5` to `node_size` (e.g. 32×32) to get grid features.  
   - Predicts per-node latent (e.g. `hidden_ch = room_num_classes`) with mean and log-variance; in training, reparameterization is used.  
   - Builds adjacency **A** = ReLU(z z^T), applies optional diagonal enhancement and normalized Laplacian.  
   - Returns **A**, pooled grid features **gx**, a **room_loss** (KL minus a diagonal term), and an auxiliary prediction **z_hat**.

2. **GCN:**  
   - Two **GCN_Layer**s: 2048 → 256 (with BN, ReLU, optional dropout), then 256 → `room_num_classes`.  
   - Input to GCN is (grid features, A); output is (N, room_num_classes, num_nodes).  
   - If `aux_pred`, the GCN output is combined with **z_hat** from SCG.

3. **Dense mask:**  
   - Reshape to (N, room_num_classes, node_H, node_W), bilinear interpolate to the spatial size of `x5`, then to the original image size.

Outputs: **room_out** (N, room_num_classes, H, W), **A**, and **room_loss** (for training).

#### 2.6 Forward Summary

- **Input:** `x` — (N, 3, H, W).
- **Outputs:** `wall_out`, `room_out`, adjacency `A`, `room_loss`.

Helper: `get_model(...)` in `mtfsm_att.py` returns an `MTFSM_ATT` instance with default or given class counts and options.

---

### 3. Graph Modules: SCG and GCN (`net/scg_gcn.py`)

#### 3.1 SCG_block (Spatial Correlation Graph)

**SCG_block** builds a **learned adjacency matrix** over a regular grid of “nodes” from the bottleneck feature map.

- **Input:** Feature map `x` (N, C, H, W).
- **Pooling:** Adaptive average pool to `node_size` (e.g. 32×32) → `gx` (N, C, node_H, node_W).
- **Latent:** Two heads from the pooled map:
  - `mu`: 3×3 conv + dropout → (N, hidden_ch, node_H, node_W).
  - `logvar`: 1×1 conv + dropout → (N, hidden_ch, node_H, node_W).
- **Sampling (training):** z = mu + std * eps, with std = exp(logvar), eps ~ N(0,1). At test time, z = mu.
- **Adjacency:** A = ReLU(z z^T) after reshaping to (N, nodes, hidden_ch). So A is (N, nodes, nodes), with nodes = node_H * node_W.
- **Diagonal and Laplacian:**
  - Diagonal entries of A are used to form a scale factor and a **diagonal loss** term (to avoid degenerate diagonals).
  - If `add_diag`, the diagonal of A is boosted before Laplacian.
  - Normalized Laplacian (with optional self-loop) is computed and returned as the graph used by the GCN.
- **Auxiliary output:** `z_hat` is a function of mu and logvar used as an auxiliary room prediction (added to GCN output when `aux_pred` is True).
- **Loss:** `room_loss = KL_loss - diagonal_loss` (KL for the latent, diagonal term for stability). This is returned and added to the room segmentation loss in training.

So SCG provides: **A** (normalized Laplacian), **gx** (grid features for GCN), **room_loss**, and **z_hat**.

#### 3.2 GCN_Layer

**GCN_Layer** is a standard graph convolution over the grid graph produced by SCG.

- **Input:** `(x, A)` — `x` (N, nodes, in_features), `A` (N, nodes, nodes).
- **Update:** `y = fc(A @ x)` where `fc` is Linear → optional BatchNorm_GCN → optional ReLU → optional Dropout.
- **Output:** `(y, A)` so that multiple layers can be chained.

**BatchNorm_GCN** is BatchNorm1d applied on the feature dimension (with permute so layout matches).

**weight_xavier_init** (and similar) can be used to initialize SCG/GCN parameters (e.g. orthogonal init for Linear/Conv2d).

---

### 4. Data Loaders (`net/dataset.py`)

**FloorplanDataset** loads image/mask pairs and produces **wall** and **room** masks aligned with the model’s class sets.

- **Directory layout:** `dataset_dir/split/JPEGImages/*.png` and `dataset_dir/split/SegmentationClass/*.png`. `split` is one of `'train'`, `'test'`, `'val'`. Image and mask filenames (without extension) must match.
- **Labels:** `dataset_dir/labelmap.txt` maps class names to RGB triplets (e.g. `class_name:R,G,B`). The dataset infers wall vs room class from fixed lists:
  - **Wall:** background, wall, doorway, window (4 classes).
  - **Room:** background, apartment_unit, hallway, elevator, stairwell, public_ammenity, balcony (7 classes).
- **`__getitem__(idx)`:** Loads RGB image and RGB mask; for each pixel, finds the matching label in the labelmap and assigns either a wall class index or a room class index (no overlap: wall pixels get room=0, room pixels get wall=0). Applies `transform` to the image; masks are converted to long tensors (and optionally passed through a minimal transform). Returns `(image, wall_mask, room_mask)`.
- **`split_rgb_mask_per_class(mask)`:** Utility to convert an RGB mask (e.g. from disk or PIL) into a single-channel index map using the same labelmap and class lists; used in evaluation/visualization (e.g. in `test_att.py`).

Transforms used in training typically include `ToTensor` and ImageNet normalization so the encoder sees the same distribution as its pretrained weights.

---

### 5. Loss: ACW (`net/acw_loss.py`)

**ACW_loss** (Adaptive Class Weight loss) combines:

1. A **per-pixel, class-weighted** regression-like term (PNC term) on softmax predictions vs one-hot targets.
2. A **Dice** term over classes; its negative log is minimized, encouraging high Dice scores.

- **Inputs:** `prediction` (N, C, H, W), `target` (N, H, W) with class indices. Optional `ignore_index` (e.g. 255) is supported.
- **One-hot encoding:** Targets are one-hot encoded; ignored pixels are masked out in both the loss and the weight map.
- **Adaptive class weight:** Running mean of class frequencies is maintained; a weight map `acw` is computed from these and from (1 + pred + one_hot) so that under-represented classes get higher weight. This map is used to weight the PNC term.
- **Formula (conceptually):** `loss = mean(acw * pnc) - log(mean_dice)`.

ACW is used in `train_att.py` for both **wall** and **room** segmentation (two separate ACW_loss instances). Room loss in training is `room_scg_loss + room_acw_loss`, and the total loss is `alpha * room_loss + (1 - alpha) * wall_loss` (e.g. `alpha = 0.5`).

---

### 6. Training (`net/train_att.py`)

- **Device:** CUDA if available, else MPS, else CPU.
- **Model:** `mtfsm_att.get_model(pretrained_encoder=True, dropout=...)`.
- **Optimizer:** Adam with configurable `lr` and `weight_decay`.
- **Loss:** Wall and room both use ACW_loss; room loss = SCG `room_loss` + ACW(room_out, room_masks). Total = `alpha * room_loss + (1 - alpha) * wall_loss`.
- **Data:** `FloorplanDataset` with `dataset_dir` and split `'train'`/`'test'`; ImageNet normalization. DataLoader with set `batch_size` and optional `num_workers`.
- **Loop:** Standard forward, loss backward, gradient clipping (e.g. max_norm=1), optimizer step. TensorBoard logs loss and (every 10 epochs) validation metrics.
- **Validation:** `validate_model` runs the net in eval mode, computes average validation loss and **JaccardIndex (IoU)** for wall and room (multiclass, 4 and 7 classes). Can optionally compute pixel accuracy.
- **Checkpoints:** Saved every 10 epochs (and at the end) under `checkpoints/att/` (or similar), including epoch, model_state_dict, optimizer_state_dict, global_step, loss. Training can be resumed with `--resume-epoch`.

---

### 7. Testing (`net/test_att.py`)

- **Model:** Same `get_model()` as in training; loads weights from a checkpoint (e.g. `../models/mtfsm_wd_10s.pth` or `checkpoints/trained_model_ep{epoch}.pth`). Uses `model_state_dict` when the checkpoint is a dict.
- **Data:** Single image (or index) from the validation set; image is normalized like in training. Ground-truth mask can be loaded and converted with `FloorplanDataset.split_rgb_mask_per_class`.
- **Inference:** `wall_pred`, `room_pred`, graph `A`, `room_loss` = net(image). Wall and room masks are argmax over the class dimension.
- **Visualization:** Builds combined wall+room mask (room indices shifted so wall and room classes don’t overlap), optional one-hot decomposition, and uses `graph` module to draw the connection graph. Saves figures (e.g. input, wall mask, room mask, combined mask, graph overlay, ground truth) to `output/pred.png`.

---

### 8. Summary

| Component   | Purpose |
|------------|---------|
| **MTFSM_ATT** | Multi-task floorplan model: ResNet-101 encoder, CAB-based multi-scale skips, ACB decoder for walls; SCG + GCN for room graph and dense room mask. |
| **SCG_block** | Builds learned grid graph (adjacency A) and grid features from bottleneck; returns A, gx, room_loss, z_hat. |
| **GCN_Layer** | Graph convolution (A @ x then fc) for refining room node features. |
| **FloorplanDataset** | Loads images and RGB masks; maps to wall (4) and room (7) indices via labelmap; returns (image, wall_mask, room_mask). |
| **ACW_loss** | Adaptive class-weighted segmentation loss (PNC + Dice) for both wall and room tasks. |
| **train_att.py** | Training with Adam, gradient clipping, TensorBoard, periodic validation (IoU), and checkpointing. |
| **test_att.py** | Load checkpoint, run inference, visualize wall/room/combined and graph. |
