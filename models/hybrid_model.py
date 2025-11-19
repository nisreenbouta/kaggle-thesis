"""
ResNet-50 + T2T-ViT Hybrid Model for Facial Emotion Recognition
"""
import torch
import torch.nn as nn
import torchvision.models as models
from einops import rearrange


class TokenToTokenTransformer(nn.Module):
    """
    Token-to-Token Vision Transformer (T2T-ViT) module
    Processes tokens from ResNet feature maps
    """
    def __init__(
        self,
        token_dim=2048,
        embed_dim=512,
        depth=6,
        num_heads=8,
        mlp_ratio=4.0,
        drop_rate=0.1,
        image_size=7
    ):
        super(TokenToTokenTransformer, self).__init__()
        self.image_size = image_size
        self.num_tokens = image_size * image_size  # 49 tokens
        
        # Token embedding: project ResNet features to transformer dimension
        self.token_embed = nn.Linear(token_dim, embed_dim)
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop_rate=drop_rate
            ) for _ in range(depth)
        ])
        
        # Layer norm
        self.norm = nn.LayerNorm(embed_dim)
        
        # Dropout
        self.dropout = nn.Dropout(drop_rate)
        
        # Initialize positional embeddings
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) feature map from ResNet
        Returns:
            (B, num_tokens, embed_dim) transformer output
        """
        B, C, H, W = x.shape
        
        # Reshape to tokens: (B, C, H, W) -> (B, H*W, C)
        x = rearrange(x, 'b c h w -> b (h w) c')
        
        # Token embedding
        x = self.token_embed(x)  # (B, num_tokens, embed_dim)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Apply dropout
        x = self.dropout(x)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.norm(x)
        
        return x


class TransformerBlock(nn.Module):
    """Transformer encoder block with multi-head self-attention"""
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop_rate=0.1):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, drop_rate)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop_rate)
    
    def forward(self, x):
        # Pre-norm architecture
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    def __init__(self, dim, num_heads, drop_rate=0.1):
        super(MultiHeadSelfAttention, self).__init__()
        assert dim % num_heads == 0
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(drop_rate)
    
    def forward(self, x):
        B, N, C = x.shape
        
        # Generate Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x


class MLP(nn.Module):
    """Multi-layer perceptron with GELU activation"""
    def __init__(self, in_features, hidden_features, drop_rate=0.1):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.dropout = nn.Dropout(drop_rate)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class ResNetT2TViT(nn.Module):
    """
    Hybrid model: ResNet-50 feature extraction + T2T-ViT classification
    """
    def __init__(
        self,
        num_classes=2,
        resnet_depth=50,
        t2t_token_dim=2048,
        t2t_embed_dim=512,
        t2t_depth=6,
        t2t_num_heads=8,
        t2t_mlp_ratio=4.0,
        t2t_drop_rate=0.1,
        t2t_image_size=7,
        pretrained=True
    ):
        super(ResNetT2TViT, self).__init__()
        
        # ResNet-50 backbone (remove final FC layer)
        if resnet_depth == 50:
            resnet = models.resnet50(pretrained=pretrained)
        else:
            raise ValueError(f"ResNet depth {resnet_depth} not supported")
        
        # Remove avgpool and fc layers
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        # Adaptive pooling to get 7x7 feature maps
        self.adaptive_pool = nn.AdaptiveAvgPool2d((t2t_image_size, t2t_image_size))
        
        # T2T-ViT module
        self.t2t_vit = TokenToTokenTransformer(
            token_dim=t2t_token_dim,
            embed_dim=t2t_embed_dim,
            depth=t2t_depth,
            num_heads=t2t_num_heads,
            mlp_ratio=t2t_mlp_ratio,
            drop_rate=t2t_drop_rate,
            image_size=t2t_image_size
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(t2t_embed_dim * t2t_image_size * t2t_image_size, 512),
            nn.ReLU(),
            nn.Dropout(t2t_drop_rate),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        # ResNet feature extraction
        features = self.resnet_backbone(x)  # (B, 2048, H, W)
        
        # Adaptive pooling to 7x7
        features = self.adaptive_pool(features)  # (B, 2048, 7, 7)
        
        # T2T-ViT processing
        tokens = self.t2t_vit(features)  # (B, 49, embed_dim)
        
        # Flatten for classification
        tokens = tokens.flatten(1)  # (B, 49 * embed_dim)
        
        # Classification
        output = self.classifier(tokens)  # (B, num_classes)
        
        return output


def create_model(config):
    """Factory function to create model from config"""
    model = ResNetT2TViT(
        num_classes=config.NUM_CLASSES,
        resnet_depth=config.RESNET_DEPTH,
        t2t_token_dim=config.T2T_TOKEN_DIM,
        t2t_embed_dim=config.T2T_EMBED_DIM,
        t2t_depth=config.T2T_DEPTH,
        t2t_num_heads=config.T2T_NUM_HEADS,
        t2t_mlp_ratio=config.T2T_MLP_RATIO,
        t2t_drop_rate=config.T2T_DROP_RATE,
        t2t_image_size=config.T2T_IMAGE_SIZE,
        pretrained=True
    )
    return model

