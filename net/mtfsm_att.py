import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

# from net.scg_gcn import SCG_block, GCN_Layer
from scg_gcn import SCG_block, GCN_Layer

#Multi-Taks Floorplan Segmentation Model with attention blocks on the skip connections
#Reference MACU-Net 

class ACB (nn.Module):
    """
    Asymmetric Channel Block
    output(x) = conv3x3(x) + conv1x3(x) + conv3x1(x)
    """
    def __init__(self, in_ch, out_ch, padding=1):
        super(ACB, self).__init__()
        #full kernel
        self.conv3x3 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=padding)
        #1x3 kernel
        self.conv1x3 = nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3), padding=(0, padding))
        #3x1 kernel
        self.conv3x1 = nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1), padding=(padding, 0))
        
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        feat = self.conv3x3(x) + self.conv1x3(x) + self.conv3x1(x)
        return self.relu(self.bn(feat))

class CAB(nn.Module):
    """
    Channel Attention Block (CAB) with Multi-Scale Skip Connections
    Aggregates features from all scales, resizes them, and applies attention.
    """
    def __init__(self, in_channels_list, out_channels):
        super(CAB, self).__init__()
        
        # Calculate total concatenated channels
        total_in_channels = sum(in_channels_list)
        
        # 1x1 Convolution to reduce channels initially [cite: 197]
        self.reduce_conv = nn.Conv2d(total_in_channels, out_channels, kernel_size=1)
        
        # Channel Attention Mechanism (CBAM style as described in MACU-Net)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        hidden_dim = max(8, out_channels // 16)
        
        self.mlp = nn.Sequential(
            nn.Conv2d(out_channels, hidden_dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, features, target_size):
        """
        features: list of feature maps from all encoder layers [x1, x2, x3, x4, x5]
        target_size: (H, W) to resize all features to match the current skip connection level
        """
        resized_features = []
        for feat in features:
            # Resize all scales to the target resolution and append to input
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            resized_features.append(feat)
            
        # Concatenate multi-scale features
        cat_feat = torch.cat(resized_features, dim=1)
        
        # Reduce channels
        x = self.reduce_conv(cat_feat)
        
        # Channel Attention
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out) # Sum and sigmoid
        
        # Realign channel weights
        return x * attention


class MTFSM_ATT(nn.Module):

    def __init__(self, wall_num_classes, room_num_classes, pretrained_encoder=False, scg_node_size=(32,32),
                 dropout=0, enhance_diag=True, aux_pred=True):

        super(MTFSM_ATT, self).__init__()

        self.wall_num_classes=wall_num_classes
        self.room_num_classes=room_num_classes
        self.aux_pred=aux_pred
        self.node_size=scg_node_size

        resnet101=resnet101 = models.resnet101(weights='DEFAULT' if pretrained_encoder else None)
        #input layer
        self.conv1=resnet101.conv1 #7x7, stride 2
        self.bn1=resnet101.bn1
        self.relu=resnet101.relu
        self.maxpool=resnet101.maxpool #3x3, stride 2
        #conv2->conv5
        self.conv2=resnet101.layer1 #256 channels
        self.conv3=resnet101.layer2 #512 channels
        self.conv4=resnet101.layer3 #1024 channels
        self.conv5=resnet101.layer4 #2048 channels

        #Encoder channel sizes
        enc_channels = [64, 256, 512, 1024, 2048]

        #Multi-Scale Skip Connections
        self.cab1 = CAB(enc_channels, 1024)
        self.cab2 = CAB(enc_channels, 512)
        self.cab3 = CAB(enc_channels, 256)
        self.cab4 = CAB(enc_channels, 64)

        #Decoder
        #WallNet
        self.upsample1 = nn.ConvTranspose2d(2048, 1024, kernel_size=2, stride=2)
        # Input to dec1 is (Upsampled(2048)->1024) + (CAB1->1024) = 2048 channels
        self.dec1 = nn.Sequential(
            ACB(2048, 1024),
            ACB(1024, 1024)
        )

        self.upsample2 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        # Input to dec2 is (Upsampled(1024)->512) + (CAB2->512) = 1024 channels
        self.dec2 = nn.Sequential(
            ACB(1024, 512),
            ACB(512, 512)
        )

        self.upsample3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        # Input to dec3 is (Upsampled(512)->256) + (CAB3->256) = 512 channels
        self.dec3 = nn.Sequential(
            ACB(512, 256),
            ACB(256, 256)
        )

        self.upsample4 = nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2)
        # Input to dec4 is (Upsampled(256)->64) + (CAB4->64) = 128 channels
        self.dec4 = nn.Sequential(
            ACB(128, 64),
            ACB(64, 64)
        )

        self.upsample5 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.final_conv = nn.Conv2d(64, self.wall_num_classes, kernel_size=1)

        #RoomNet
        self.graph_layers1 = GCN_Layer(2048, 256, bnorm=True, activation=nn.ReLU(True), dropout=dropout)

        self.graph_layers2 = GCN_Layer(256, self.room_num_classes, bnorm=False, activation=None)

        self.scg = SCG_block(in_ch=2048,
                             hidden_ch=self.room_num_classes,
                             node_size=scg_node_size,
                             add_diag=enhance_diag,
                             dropout=dropout)

    def forward(self, x):
        x_size=x.size()
        #Encoder
        x1=self.conv1(x)
        x1=self.bn1(x1)
        x1=self.relu(x1)
        x1_pool=self.maxpool(x1)

        x2=self.conv2(x1_pool)
        x3=self.conv3(x2)
        x4=self.conv4(x3)
        x5=self.conv5(x4)

        encoder_features = [x1, x2, x3, x4, x5]
        #Multi-Scale Skip Connections
        skip1 = self.cab1(encoder_features, target_size=x4.shape[2:])
        skip2 = self.cab2(encoder_features, target_size=x3.shape[2:])
        skip3 = self.cab3(encoder_features, target_size=x2.shape[2:])
        skip4 = self.cab4(encoder_features, target_size=x1.shape[2:])

        #WallNet
        d1 = self.upsample1(x5)
        # Diff correction for padding issues if any
        if d1.shape[2:] != skip1.shape[2:]:
            d1 = F.interpolate(d1, size=skip1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, skip1], dim=1) # Concatenate with CAB output
        d1 = self.dec1(d1)

        # Stage 2
        d2 = self.upsample2(d1)
        if d2.shape[2:] != skip2.shape[2:]:
            d2 = F.interpolate(d2, size=skip2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, skip2], dim=1)
        d2 = self.dec2(d2)

        # Stage 3
        d3 = self.upsample3(d2)
        if d3.shape[2:] != skip3.shape[2:]:
            d3 = F.interpolate(d3, size=skip3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, skip3], dim=1)
        d3 = self.dec3(d3)

        # Stage 4
        d4 = self.upsample4(d3)
        if d4.shape[2:] != skip4.shape[2:]:
            d4 = F.interpolate(d4, size=skip4.shape[2:], mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, skip4], dim=1)
        d4 = self.dec4(d4)

        # Final
        d5 = self.upsample5(d4)
        wall_out = self.final_conv(d5)
        # Resize to original input size if necessary
        if wall_out.shape[2:] != x_size[2:]:
            wall_out = F.interpolate(wall_out, x_size[2:], mode='bilinear', align_corners=False)

        #RoomNet
        B, C, H, W = x5.size()

        A, gx, room_loss, z_hat = self.scg(x5)
        gx, _ = self.graph_layers2(self.graph_layers1((gx.view(B, -1, C), A)))
        if self.aux_pred:
            gx += z_hat
        gx = gx.view(B, self.room_num_classes, self.node_size[0], self.node_size[1])
        gx = F.interpolate(gx, (H, W), mode='bilinear', align_corners=False)

        room_out=F.interpolate(gx, x_size[2:], mode='bilinear', align_corners=False)

        return wall_out, room_out, A, room_loss
    
def get_model(wall_num_classes=4, room_num_classes=7, pretrained_encoder=False, dropout=0):
    return MTFSM_ATT(wall_num_classes=wall_num_classes, room_num_classes=room_num_classes, pretrained_encoder=pretrained_encoder, dropout=dropout)