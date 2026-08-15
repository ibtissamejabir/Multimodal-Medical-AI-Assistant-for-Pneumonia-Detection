import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, DenseNet121_Weights
from transformers import AutoModel

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim)
        )
    
    def forward(self, x):
        return F.normalize(self.fc(x), dim=-1)

class MultimodalPneumoniaModel(nn.Module):
    def __init__(self, shared_dim=512, temperature=0.07):
        super().__init__()
        # Learned scale parameter used to un-compress the shared latent space (Section 3.5.3)
        self.temperature = nn.Parameter(torch.tensor(temperature))
        
        # === Image Branch (Section 3.5.1) ===
        self.densenet = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        self.densenet.classifier = nn.Identity()
        self.img_projection = ProjectionHead(1024, shared_dim)
        
        # === Text Branch (Section 3.5.2) ===
        self.biobert = AutoModel.from_pretrained(
            "/Users/Zhuanz/Desktop/final model/biobert_best", 
            local_files_only=True
        )
        self.text_projection = ProjectionHead(768, shared_dim)
        
        # ======================================================
        # NEW ADDITIONS: THESIS STAGE 2 COMPONENT MODULES
        # ======================================================
        # Section 3.5.4: Cross-Attention layers for token-to-patch mapping
        self.img_to_txt_attn = nn.MultiheadAttention(embed_dim=shared_dim, num_heads=8, batch_first=True)
        self.txt_to_img_attn = nn.MultiheadAttention(embed_dim=shared_dim, num_heads=8, batch_first=True)
        
        # Section 3.6.5: Multimodal MLP Prediction Classification Head
        self.mlp_classifier = nn.Sequential(
            nn.Linear(shared_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 1)  # Outputs a single continuous classification logit
        )

    def encode_image(self, x):
        features = self.densenet.features(x)
        features = F.relu(features, inplace=True)
        pooled = F.adaptive_avg_pool2d(features, (1, 1))
        pooled = pooled.view(pooled.size(0), -1)   # [Batch, 1024]
        return self.img_projection(pooled)

    def encode_text(self, input_ids, attention_mask):
        out = self.biobert(input_ids=input_ids, attention_mask=attention_mask)
        return self.text_projection(out.last_hidden_state[:, 0])  # Global CLS vector

    def forward(self, images, input_ids, attention_mask):
        """Keeps Stage 1 Contrastive Inference active for backward compatibility"""
        return self.encode_image(images), self.encode_text(input_ids, attention_mask)

    # ======================================================
    # NEW THESIS ROADMAP FUNCTION: STAGE 2 INFERENCE PIPELINE
    # ======================================================
    def forward_stage2(self, images, input_ids, attention_mask):
        """
        Thesis Sections 3.5.4 & 3.6.5:
        Passes visual artifacts and text tokens through bidirectional cross-attention,
        then feeds them into the MLP classifier head for direct pneumonia assessment.
        """
        # 1. Extract underlying embeddings and shape them into sequences [Batch, Tokens/Patches, Dimension]
        img_feats = self.encode_image(images).unsqueeze(1)  # Shape: [Batch, 1, 512]
        txt_feats = self.encode_text(input_ids, attention_mask).unsqueeze(1)  # Shape: [Batch, 1, 512]
        
        # 2. Section 3.5.4: Run Bidirectional Information Flow
        # Image-to-Text Attention
        attn_img, _ = self.img_to_txt_attn(query=img_feats, key=txt_feats, value=txt_feats)
        # Text-to-Image Attention
        attn_txt, _ = self.txt_to_img_attn(query=txt_feats, key=img_feats, value=img_feats)
        
        # 3. Flatten sequence tokens out of cross matrices
        attn_img = attn_img.squeeze(1)
        attn_txt = attn_txt.squeeze(1)
        
        # 4. Concatenate cross features together: Shape [Batch, 1024]
        fused_representation = torch.cat((attn_img, attn_txt), dim=-1)
        
        # 5. Section 3.6.5: Run through the prediction head to get a probability output
        logits = self.mlp_classifier(fused_representation)
        
        # Apply Sigmoid activation map function to force prediction between 0.0 and 1.0
        probabilities = torch.sigmoid(logits)
        return probabilities