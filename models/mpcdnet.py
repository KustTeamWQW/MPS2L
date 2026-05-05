

import torch
from torch import nn

import torch.nn.functional as F

def nlc_to_nchw(x):
    B, L, C = x.shape
    size = int(L**0.5)
    return x.transpose(1, 2).reshape(B, C, size, size)

def nchw_to_nlc(x):
    return x.flatten(2).transpose(1, 2).contiguous()

def drop_path_f(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path_f(x, self.drop_prob, self.training)

class MixFFN(nn.Module):
    def __init__(self,
                 embed_dim,
                 feedforward_channels,
                 act=None,
                 ffn_drop=0.,
                 dropout_layer=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.feedforward_channels = feedforward_channels
        self.activate = act()

        fc1 = nn.Conv2d(
            in_channels=embed_dim,
            out_channels=feedforward_channels,
            kernel_size=1,
            stride=1,
            bias=True)
        pe_conv = nn.Conv2d(
            in_channels=feedforward_channels,
            out_channels=feedforward_channels,
            kernel_size=3,
            stride=1,
            padding=(3 - 1) // 2,
            bias=True,
            groups=feedforward_channels)
        fc2 = nn.Conv2d(
            in_channels=feedforward_channels,
            out_channels=embed_dim,
            kernel_size=1,
            stride=1,
            bias=True)
        drop = nn.Dropout(ffn_drop)

        layers = [fc1, pe_conv, self.activate, drop, fc2, drop]
        self.layers = nn.Sequential(*layers)
        self.dropout_layer = dropout_layer if dropout_layer!=None else nn.Identity()

    def forward(self, x, identity=None):
        out = nlc_to_nchw(x)
        out = self.layers(out)
        out = nchw_to_nlc(out)
        if identity is None:
            identity = x
        return identity + self.dropout_layer(out)

class EfficientMultiheadAttention(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=None,
                 batch_first=True,
                 qkv_bias=False,
                 norm=None,
                 sr_ratio=1):
        super().__init__()
        self.batch_first = batch_first
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                in_channels=embed_dim,
                out_channels=embed_dim,
                kernel_size=sr_ratio,
                stride=sr_ratio)
            # The ret[0] of build_norm_layer is norm name.
            self.norm = norm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, attn_drop, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)
        self.dropout_layer = dropout_layer if dropout_layer!=None else nn.Identity()

    def forward(self, x, identity=None):
        x_q = x
        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x

        if identity is None:
            identity = x_q

        if self.batch_first:
            x_q = x_q.transpose(0, 1)
            x_kv = x_kv.transpose(0, 1)

        out = self.attn(query=x_q, key=x_kv, value=x_kv)[0]

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))

class TransformerBlock(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 feedforward_channels,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 qkv_bias=True,
                 act=None,
                 norm=None,
                 batch_first=True,
                 sr_ratio=1):
        super().__init__()
        self.norm1 = norm(embed_dim)
        self.attn = EfficientMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attn_drop=attn_drop_rate,
            proj_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            batch_first=batch_first,
            qkv_bias=qkv_bias,
            norm=norm,
            sr_ratio=sr_ratio)
        
        self.norm2 = norm(embed_dim)
        self.ffn = MixFFN(
            embed_dim=embed_dim,
            feedforward_channels=feedforward_channels,
            ffn_drop=drop_rate,
            dropout_layer=DropPath(drop_prob=drop_path_rate),
            act=act)
        
    def forward(self, x):
        x = self.attn(self.norm1(x), identity=x)
        x = self.ffn(self.norm2(x), identity=x)
        return x

class PatchEmbed(nn.Module):
    def __init__(self,
                 in_c,
                 embed_dim,
                 kernel_size,
                 stride,
                 dilation=1,
                 bias=True,
                 norm=None):
        super().__init__()
        #暂时不考虑尺寸不匹配问题，需要时再看opencd的
        self.patch_embed = nn.Conv2d(in_channels=in_c,
                                     out_channels=embed_dim,
                                     kernel_size=kernel_size,
                                     stride=stride,
                                     padding=kernel_size//2,
                                     dilation=dilation,
                                     bias=bias)
        if norm!=None:
            self.norm = norm(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.patch_embed(x)
        # out_size = (x.shape[2], x.shape[3])
        x = x.flatten(2).transpose(1, 2)
        if self.norm!=None:
            x = self.norm(x)
        return x

class ChannelExchange(nn.Module):
    def __init__(self, in_c, ratio=16):
        super(ChannelExchange, self).__init__()
        self.in_c = in_c
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fusion = nn.Conv2d(in_c*2, in_c, 1, bias=False)
        self.fc1 = nn.Conv2d(in_c, in_c // ratio, 1, bias=False)
        self.gelu1 = nn.GELU()
        self.fc2 = nn.Conv2d(in_c // ratio, in_c, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    # def forward(self, x1, x2, ia_ratio=0.25):
    #     if ia_ratio == 0.:
    #         return x1, x2
    #     B = x1.shape[0]
    #     x = torch.concat([x1.clone(), x2.clone()], dim=1)
    #     x = self.fusion(x)
    #     avg_out = self.fc2(self.gelu1(self.fc1(self.avg_pool(x))))
    #     max_out = self.fc2(self.gelu1(self.fc1(self.max_pool(x))))
    #     attns = self.sigmoid(avg_out + max_out)
    #     for idx in range(B):
    #         _, ex_channels = attns[idx].view(self.in_c).topk(int(ia_ratio * self.in_c), largest=True)
    #         # 可以直接用channel索引选中所有exchannel
    #         for c in ex_channels:
    #             tmp = x1[idx][c].clone()
    #             x1[idx][c] = x2[idx][c].clone()
    #             x2[idx][c] = tmp.clone()
    #     return x1, x2

    # def forward(self, x1, x2, ia_ratio=0.25):
    #     C = x1.shape[1]
    #     num_replace = int(C*ia_ratio)
    #     indices = torch.randperm(C)
    #     replace_indices = indices[:num_replace]
    #     x1e, x2e = x1.clone(), x2.clone()
    #     x1e[:, replace_indices, ...], x2e[:, replace_indices, ...] = x2[:, replace_indices, ...], x1[:, replace_indices, ...]
    #     return x1e, x2e

    def forward(self, x1, x2, ia_ratio=0.25):
        if ia_ratio == 0.:
            return x1, x2
        B = x1.shape[0]
        x = torch.concat([x1.clone(), x2.clone()], dim=1)
        x = self.fusion(x)
        avg_out = self.fc2(self.gelu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.gelu1(self.fc1(self.max_pool(x))))
        attns = self.sigmoid(avg_out + max_out)

        broadcast_mask = torch.zeros_like(x1).bool()
        for idx in range(B):
            _, ex_channels = attns[idx].view(self.in_c).topk(int(ia_ratio * self.in_c), largest=True)
            broadcast_mask[idx, ex_channels, ...] = True
        x1e, x2e = x1.clone(), x2.clone()
        x1e[broadcast_mask], x2e[broadcast_mask] = x2[broadcast_mask], x1[broadcast_mask]
        return x1e, x2e


# tensor[B,:,[ws],[hs]]是不可行的，可以对attn矩阵找到25%的阈值，大于阈值的为True，其他为False
# 不分块其实挺好，让注意力自己决定要不要分块
class SpatialExchange(nn.Module):
    def __init__(self, in_c, kernel_size=7):
        super(SpatialExchange, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.fusion = nn.Conv2d(in_c*2, in_c, 1, bias=False)
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)  # 7,3     3,1
        self.sigmoid = nn.Sigmoid()

    # def forward(self, x1, x2, ia_ratio=0.25):
    #     if ia_ratio == 0.:
    #         return x1, x2
    #     x = torch.concat([x1.clone(), x2.clone()], dim=1)
    #     x = self.fusion(x)
    #     B,C,W,H = x.shape
    #     avg_out = torch.mean(x, dim=1, keepdim=True)
    #     max_out, _ = torch.max(x, dim=1, keepdim=True)
    #     x = torch.cat([avg_out, max_out], dim=1)
    #     attns = self.sigmoid(self.conv1(x))
    #     for idx in range(B):
    #         threshold_value = attns[idx].view(W * H).topk(int(ia_ratio * W * H), largest=True)[0].min()
    #         ex_indices = torch.zeros(1,W,H).bool()
    #         ex_indices[attns[idx,...]>=threshold_value] = True
            
    #         tmp = x1[idx][ex_indices.repeat(C,1,1)].clone()
    #         x1[idx][ex_indices.repeat(C,1,1)] = x2[idx][ex_indices.repeat(C,1,1)].clone()
    #         x2[idx][ex_indices.repeat(C,1,1)] = tmp
    #     return x1, x2

    # def forward(self, x1, x2, ia_ratio=0.25):
    #     size = x1.shape[-1]
    #     patch_size=8
    #     num_row_patch = (size//patch_size)
    #     num_patch = num_row_patch**2
    #     num_replace = int(num_patch*ia_ratio)
    #     replace_indices = torch.randperm(num_patch)[:num_replace]

    #     broadcast_mask = torch.zeros_like(x1).bool()
    #     for idx in replace_indices:
    #         row = idx//num_row_patch
    #         col = idx%num_row_patch
    #         broadcast_mask[:, :, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = True
    #     x1e, x2e = x1.clone(), x2.clone()
    #     x1e[broadcast_mask], x2e[broadcast_mask] = x2[broadcast_mask], x1[broadcast_mask]
    #     return x1e, x2e
    
    def forward(self, x1, x2, ia_ratio=0.25):
        if ia_ratio == 0.:
            return x1, x2
        x = torch.concat([x1.clone(), x2.clone()], dim=1)
        x = self.fusion(x)
        B,C,W,H = x.shape
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        attns = self.sigmoid(self.conv1(x))

        broadcast_mask = torch.zeros_like(x1).bool()
        for idx in range(B):
            threshold_value = attns[idx].view(W * H).topk(int(ia_ratio * W * H), largest=True)[0].min()
            broadcast_mask[idx, :, attns[idx,...].squeeze()>=threshold_value] = True
        x1e, x2e = x1.clone(), x2.clone()
        x1e[broadcast_mask], x2e[broadcast_mask] = x2[broadcast_mask], x1[broadcast_mask]
        return x1e, x2e

class NoneEx(nn.Module):
    def __init__(self):
        super(NoneEx, self).__init__()
        self.ex = nn.Identity()
    def forward(self, x1, x2, ex_ratio=0):
        return self.ex(x1), self.ex(x2)

class Encoder(nn.Module):
    def __init__(self, 
                 in_c=3,
                 embed_dim=64,
                 num_layers=[3, 4, 6, 3],
                 num_heads=[1, 2, 4, 8],
                 patch_sizes=[7, 3, 3, 3],
                 strides=[4, 2, 2, 2],
                 sr_ratios=[8, 4, 2, 1],
                 mlp_ratio=4,
                 qkv_bias=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act=nn.GELU,
                 norm=nn.LayerNorm,
                 ex_ratio=[0., 0., 0., 0.]):
        super(Encoder, self).__init__()

        self.ex_ratio = ex_ratio
        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ]
        cur = 0
        self.layers = nn.ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dim_i = embed_dim * num_heads[i]
            patch_embed = PatchEmbed(
                in_c=in_c,
                embed_dim=embed_dim_i,
                kernel_size=patch_sizes[i],
                stride=strides[i],
                norm=nn.LayerNorm)
            layer = nn.ModuleList([
                TransformerBlock(
                    embed_dim=embed_dim_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * embed_dim_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act=act,
                    norm=norm,
                    sr_ratio=sr_ratios[i]) for idx in range(num_layer)
            ])
            norm_tmp = norm(embed_dim_i)
            self.layers.append(nn.ModuleList([patch_embed, layer, norm_tmp]))
            in_c = embed_dim_i
            cur += num_layer
        self.ex_layers = nn.ModuleList([
            NoneEx(),
            SpatialExchange(in_c=embed_dim * num_heads[1]),
            ChannelExchange(in_c=embed_dim * num_heads[2]),
            ChannelExchange(in_c=embed_dim * num_heads[3])
        ])

    def forward(self, x1, x2):
        x1s = []
        x2s = []
        for i, layer in enumerate(self.layers):
            x1 = layer[0](x1)
            for block in layer[1]:
                x1 = block(x1)
            x1 = layer[2](x1)
            x1 = nlc_to_nchw(x1)

            x2 = layer[0](x2)
            for block in layer[1]:
                x2 = block(x2)
            x2 = layer[2](x2)
            x2 = nlc_to_nchw(x2)

            x1, x2 = self.ex_layers[i](x1, x2, self.ex_ratio[i])
            x1s.append(x1)
            x2s.append(x2)
              
        return x1s, x2s

class PatchExpand(nn.Module):
    def __init__(self, in_c, out_c, norm=None):
        super(PatchExpand, self).__init__()
        self.patch_expand = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, bias=False)
        if norm != None:
            self.norm = norm(out_c)
        else:
            self.norm = None

    def forward(self, x):
        x = self.patch_expand(x)
        x = x.flatten(2).transpose(1, 2)
        if self.norm!=None:
            x = self.norm(x)
        return x

class Reconstructor(nn.Module):
    def __init__(self, in_c, shape, embed_dim=64, num_layers=[2,2,2],
                 num_heads=[4,2,1], sr_ratios=[1,2,4],
                 mlp_ratio=2, qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 act=nn.GELU, norm=nn.LayerNorm,):
        super(Reconstructor, self).__init__()

        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ]
        cur = 0
        self.layers = nn.ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dim_i = embed_dim * num_heads[i]
            patch_expand = PatchExpand(in_c, embed_dim_i, norm=norm)
            layer = nn.ModuleList([
                TransformerBlock(
                    embed_dim=embed_dim_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * embed_dim_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act=act,
                    norm=norm,
                    sr_ratio=sr_ratios[i]) for idx in range(num_layer)
            ])
            norm_tmp = norm(embed_dim_i)
            self.layers.append(nn.ModuleList([patch_expand, layer, norm_tmp]))
            in_c = embed_dim_i
            cur += num_layer
        self.head = nn.Sequential(
            nn.ConvTranspose2d(in_channels=embed_dim * num_heads[-1], 
                               out_channels=embed_dim//2, 
                               kernel_size=4, stride=4, bias=False),
            nn.LayerNorm([embed_dim//2]+shape),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, 3, kernel_size=1)
        )
    def forward(self, x):
        for layer in self.layers:
            x = layer[0](x)
            for block in layer[1]:
                x = block(x)
            x = layer[2](x)
            x = nlc_to_nchw(x)
        return self.head(x)

class MPNet(nn.Module):
    def __init__(self, in_c=3, embed_dim=64, shape=[256,256], stage='Early',
                 num_layers=[3, 4, 6, 3], num_heads=[1, 2, 4, 8],
                 sr_ratios=[8, 4, 2, 1], mlp_ratio=4,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 rs_num_layers=[2,2,2], rs_mlp_ratio=2):
        super().__init__()
        self.state = stage
        self.mask_ratio = 0.7
        self.encoder = Encoder(in_c=in_c, embed_dim=embed_dim, 
                               num_layers=num_layers, num_heads=num_heads,
                               sr_ratios=sr_ratios, mlp_ratio=mlp_ratio,
                               drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, 
                               drop_path_rate=drop_path_rate)
        self.decoder = Reconstructor(in_c=embed_dim*num_heads[-1], shape=shape, 
                                     embed_dim=embed_dim, num_layers=rs_num_layers,
                                     mlp_ratio=rs_mlp_ratio)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[
                1] * m.out_channels
            fan_out //= m.groups
            nn.init.normal_(m.weight, mean=0, std=torch.sqrt( torch.tensor(2.0 / fan_out) ))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def random_mask(self, t1, t2, patch_size=16):
        img_size = t1.shape[2]
        device = t1.device
        num_row_patch = img_size//patch_size
        num_patches = num_row_patch**2
        len_mask = int(num_patches * self.mask_ratio)
        mask_indices = torch.randperm(num_patches)[:len_mask]
        mask_patch = torch.nn.Parameter(torch.zeros(1, 3, patch_size, patch_size))
        mask_idx_matix = torch.zeros(1, 1, img_size, img_size).to(device)

        for idx in mask_indices:
            row = idx//num_row_patch
            col = idx%num_row_patch
            t1[:, :, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = mask_patch.repeat(1,1,1,1)
            t2[:, :, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = mask_patch.repeat(1,1,1,1)
            mask_idx_matix[0, 0, row*patch_size:(row+1)*patch_size, col*patch_size:(col+1)*patch_size] = 1.

        return t1, t2, mask_idx_matix

    def loss_forward(self, x1, x2, x1_m, x2_m, mask_idx_matix):
        if self.state == 'Early':
            loss = (x1 - x1_m) ** 2 + (x2 - x2_m) ** 2
        else:
            loss = (x1 - x2_m) ** 2 + (x2 - x1_m) ** 2
        loss = (loss*mask_idx_matix).sum() / mask_idx_matix.sum() #除以b*c*img_size*img_size是算均值，这样是算mask部分的均值

        return loss

    def forward(self, x1, x2):
        x1_m, x2_m, mask_idx_matix = self.random_mask(x1.clone(), x2.clone())
        x1ms, x2ms = self.encoder(x1_m, x2_m)
        x1_m, x2_m = self.decoder(x1ms[-1]), self.decoder(x2ms[-1])
        return self.loss_forward(x1, x2, x1_m, x2_m, mask_idx_matix)

class FusionBlock(nn.Module):
    def __init__(self, embed_dim):
        super(FusionBlock, self).__init__()
        kernel_size = 5
        self.flow_make = nn.Sequential(
            nn.Conv2d(embed_dim*2, embed_dim, kernel_size=kernel_size, padding=(kernel_size-1)//2, bias=True, groups=embed_dim//2),
            nn.InstanceNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, 4, kernel_size=1, padding=0, bias=False),
        )

    def warp(self, x, flow):
        n, _, h, w = x.size()

        norm = torch.tensor([[[[w, h]]]]).type_as(x).to(x.device)
        col = torch.linspace(-1.0, 1.0, h).view(-1, 1).repeat(1, w)
        row = torch.linspace(-1.0, 1.0, w).repeat(h, 1)
        grid = torch.cat((row.unsqueeze(2), col.unsqueeze(2)), 2)
        grid = grid.repeat(n, 1, 1, 1).type_as(x).to(x.device)
        grid = grid + flow.permute(0, 2, 3, 1) / norm

        output = F.grid_sample(x, grid, align_corners=True)
        return output

    def forward(self, x1, x2):
        output = torch.cat([x1, x2], dim=1)
        flow = self.flow_make(output)
        f1, f2 = torch.chunk(flow, 2, dim=1)
        x1_feat = self.warp(x1, f1) - x2
        x2_feat = self.warp(x2, f2) - x1

        return torch.cat([x1_feat, x2_feat], dim=1)

class CDHead(nn.Module):
    def __init__(self, embed_dim, out_c, shape):
        super(CDHead, self).__init__()
        self.discriminator = nn.Sequential(
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=1),
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=3, padding=(3 - 1) // 2, groups=embed_dim),
            nn.GELU(),
            nn.Conv2d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=1),
            nn.LayerNorm([embed_dim]+shape),
            nn.GELU(),
        )
        shape = [i*4 for i in shape]
        self.seg = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim//4, kernel_size=4, stride=4, bias=False),
            nn.LayerNorm([embed_dim//4]+shape),
            nn.GELU(),
            nn.Conv2d(embed_dim//4, out_c, kernel_size=1),
        )

    def forward(self, x):
        return self.seg(self.discriminator(x))

class Detector(nn.Module):
    def __init__(self, in_channels, uniform_c, out_c, shape):
        super(Detector, self).__init__()
        self.num_inputs = len(in_channels)
        self.channel_unify = nn.ModuleList()
        for i in range(self.num_inputs):
            self.channel_unify.append(
                nn.Sequential(
                    nn.Conv2d(in_channels=in_channels[i], out_channels=uniform_c,kernel_size=1),
                    nn.LayerNorm([uniform_c]+shape[i]),
                    nn.GELU()
                )
            )
        self.shape_unify = nn.ModuleList()
        for i in range(1, self.num_inputs):
            self.shape_unify.append(
                nn.Sequential(
                    torch.nn.ConvTranspose2d(uniform_c, uniform_c, kernel_size=2**i, stride=2**i, bias=False),
                    nn.LayerNorm([uniform_c]+shape[0]),
                    nn.GELU()
                )
            )
        self.shape_unify.insert(0, nn.Identity()) 
        self.cat_conv = nn.Sequential(
                            nn.Conv2d(in_channels=uniform_c*self.num_inputs, out_channels=uniform_c//2,kernel_size=1),
                            nn.LayerNorm([uniform_c//2]+shape[0]),
                            nn.GELU()
                        )
        self.fusion = FusionBlock(uniform_c//2)
        self.head = CDHead(uniform_c, out_c, shape[0])

    def forward(self, x1s, x2s):
        for i in range(self.num_inputs):
            x1s[i] = self.channel_unify[i](x1s[i])
            x1s[i] = self.shape_unify[i](x1s[i])

            x2s[i] = self.channel_unify[i](x2s[i])
            x2s[i] = self.shape_unify[i](x2s[i])

        x1 = self.cat_conv(torch.cat(x1s, dim=1))
        x2 = self.cat_conv(torch.cat(x2s, dim=1))
        return self.head(self.fusion(x1, x2))

class MPCDNet(nn.Module):
    def __init__(self, in_c=3, embed_dim=64, 
                 num_layers=[3, 4, 6, 3], num_heads=[1, 2, 4, 8],
                 sr_ratios=[8, 4, 2, 1], mlp_ratio=4,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 ex_ratio=[0., 0.35, 0.25, 0.15], uniform_c = 128, out_c=2):
        super(MPCDNet, self).__init__()
        self.encoder = Encoder(in_c=in_c, embed_dim=embed_dim, 
                               num_layers=num_layers, num_heads=num_heads,
                               sr_ratios=sr_ratios, mlp_ratio=mlp_ratio,
                               drop_rate=drop_rate, attn_drop_rate=attn_drop_rate, 
                               drop_path_rate=drop_path_rate,
                               ex_ratio=ex_ratio)
        in_channels = [embed_dim*i for i in num_heads]
        self.detecor = Detector(in_channels, uniform_c=uniform_c, out_c=out_c, shape=[[64,64],[32,32],[16,16],[8,8]])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[
                1] * m.out_channels
            fan_out //= m.groups
            nn.init.normal_(m.weight, mean=0, std=torch.sqrt( torch.tensor(2.0 / fan_out) ))
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, t1, t2):
        x1s, x2s = self.encoder(t1, t2)
        return self.detecor(x1s, x2s)




