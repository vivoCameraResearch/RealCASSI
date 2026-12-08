import os
import sys
sys.path.append(os.getcwd())
# 让 `from models... / from my_utils...` 在任意工作目录下都可导入
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import DDPMScheduler
from models.autoencoder_kl import AutoencoderKL
from models.unet_2d_condition import UNet2DConditionModel
from peft import LoraConfig

from my_utils.vaehook import VAEHook, perfcount

'''
此函数的作用是加载 VAE 模型，并在其编码器中注入 LoRA 适配器(adapter)
在不修改主模型参数的前提下, 注入轻量、可训练的模块(LoRA)以实现快速微调或特定任务适配
'''
def initialize_vae(args):
    # 从预训练模型路径中加载 VAE 模型。
    # 使用的是 AutoencoderKL 类，并从指定路径的 vae 子文件夹中加载权重。
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
    # 将整个 VAE 模型的参数冻结，使其在训练过程中不参与反向传播（不更新权重）。
    vae.requires_grad_(False)
    # 将模型设置为训练模式（train mode），即启用 Dropout、BatchNorm 等训练行为。
    # 尽管 requires_grad 是 False，但有些层（如 LayerNorm）在训练模式和推理模式下行为不同。
    vae.train()
    
    # 定义一个空列表，用于收集将在编码器中注入 LoRA 的目标模块名称（如某些卷积层、注意力映射层）。
    l_target_modules_encoder = []
    # 定义一个字符串列表，表示需要匹配的模块名称模式。
    l_grep = ["conv1","conv2","conv_in", "conv_shortcut", "conv", "conv_out", "to_k", "to_q", "to_v", "to_out.0"]
    # 遍历VAE中所有的参数，n是参数 p是张量
    for n, p in vae.named_parameters():
        # 如果参数名称中包含 "bias" 或 "norm"，则跳过这些参数。
        # 通常不会在偏置项或归一化层中注入 LoRA，因为它们对结构影响不大。
        if "bias" in n or "norm" in n: 
            continue      
        for pattern in l_grep:
            # 如果参数名称中既包含目标模式（如 "conv1"）又包含 "encoder"，则认为是编码器中的目标层。
            # 将其加入目标模块列表（去掉 ".weight"，只保留模块层名）。
            if pattern in n and ("encoder" in n):
                l_target_modules_encoder.append(n.replace(".weight",""))
            # 如果参数名称中包含 "quant_conv" 但不包含 "post_quant_conv"，也将其视为目标模块。
            # 这是为了支持 VAE 编码器中特定的量化卷积层（如 encoder 的压缩部分）。
            elif ('quant_conv' in n) and ('post_quant_conv' not in n):
                l_target_modules_encoder.append(n.replace(".weight",""))
    # 构建一个 LoRA 配置对象：
    # - r 是低秩矩阵的秩（控制参数量），从 args.lora_rank 获取；
    # - init_lora_weights 表示初始化方式，这里使用高斯分布；
    # - target_modules 是上面收集的目标模块名列表，即在哪些层注入 LoRA。
    lora_conf_encoder = LoraConfig(r=args.lora_rank, init_lora_weights="gaussian",target_modules=l_target_modules_encoder)
    # 在 VAE 中添加一个名为 "default_encoder" 的 LoRA adapter，并应用刚刚定义的配置。
    # 这将在编码器的目标层中注入可训练的 LoRA 模块，后续可单独训练这些模块。
    vae.add_adapter(lora_conf_encoder, adapter_name="default_encoder")

    return vae, l_target_modules_encoder

'''
此函数的作用将 LoRA 注入到一个扩散模型中的 UNet 模块（用于图像生成/还原），实现轻量微调
'''
def initialize_unet(args, return_lora_module_names=False, pretrained_model_name_or_path=None):
    # 从预训练模型中加载 UNet2DConditionModel（用于扩散模型的主干网络），并指定子目录为 "unet"
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
    unet.requires_grad_(False)
    unet.train()

    # 三个空列表，分别存储encoder decoder或者其他层（中间块、投影块）需要注入的模块
    l_target_modules_encoder, l_target_modules_decoder, l_modules_others = [], [], []
    # 注意力层、卷积层、前馈网络中的投影层
    l_grep = ["to_k", "to_q", "to_v", "to_out.0", "conv", "conv1", "conv2", "conv_in", "conv_shortcut", "conv_out", "proj_out", "proj_in", "ff.net.2", "ff.net.0.proj"]
    for n, p in unet.named_parameters():
        if "bias" in n or "norm" in n:
            continue
        for pattern in l_grep:
            #如果参数名中包含当前关键词，并且是在 down_blocks 或 conv_in 中出现的：
            # 则认为是编码器部分，收集到 l_target_modules_encoder。
            if pattern in n and ("down_blocks" in n or "conv_in" in n):
                l_target_modules_encoder.append(n.replace(".weight",""))
                # 找到一个匹配后，跳出当前的关键词匹配循环，避免重复匹配同一个模块
                break
            elif pattern in n and ("up_blocks" in n or "conv_out" in n):
                l_target_modules_decoder.append(n.replace(".weight",""))
                break
            elif pattern in n:
                l_modules_others.append(n.replace(".weight",""))
                break
    # 设置LoRA的配置对象，分别为encoder  decoder 其他中间层都构建
    lora_conf_encoder = LoraConfig(r=args.lora_rank, init_lora_weights="gaussian",target_modules=l_target_modules_encoder)
    lora_conf_decoder = LoraConfig(r=args.lora_rank, init_lora_weights="gaussian",target_modules=l_target_modules_decoder)
    lora_conf_others = LoraConfig(r=args.lora_rank, init_lora_weights="gaussian",target_modules=l_modules_others)
    # 添加对应的 LoRA adapter块
    unet.add_adapter(lora_conf_encoder, adapter_name="default_encoder")
    unet.add_adapter(lora_conf_decoder, adapter_name="default_decoder")
    unet.add_adapter(lora_conf_others, adapter_name="default_others")

    return unet, l_target_modules_encoder, l_target_modules_decoder, l_modules_others

'''
Conclusion: 利用LoRA微调某个网络的标准步骤
1. 加载待微调的预训练模型
2. 冻结原始模型参数，仅使用 LoRA 进行微调，“训练”只发生在后续注入的 LoRA adapter 模块上。
3. 定位出想注入 LoRA 的子模块名称,根据模块名中是否包含关键词（如 conv, to_k, to_v 等）来识别关键子模块, 最终得到一批模块名称，如 "down_blocks.0.attn1.to_q"（不带 .weight）
4. 为这些模块构建 LoRA 注入配置 对应的秩和模块名称、初始化方法
5. 将 LoRA adapter 注入模型
'''

# 对应图2左侧：VAE encoder、diffusion 与 VAE decoder 部分

class OSEDiff_gen(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        # 加载 tokenizer，用于将文本 prompt 编码为 token ids
        self.tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
         # 加载 CLIP 文本编码器，将 token ids 编码为嵌入向量，并放到 CUDA 上
        self.text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder").cuda()
        # 加载 DDPM 的时间步调度器，用于采样过程中的去噪
        self.noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        # 设置去噪调度器的时间步为 1（推理时用单步），放到 CUDA 上
        self.noise_scheduler.set_timesteps(1, device="cuda")
        # 将累计 alpha 参数移动到 CUDA 上
        self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.cuda()
        self.args = args

        # 初始化带 LoRA 模块的 VAE，并记录参与微调的模块名
        self.vae, self.lora_vae_modules_encoder = initialize_vae(self.args)
        # 初始化带 LoRA 模块的 UNet，同样记录模块名
        self.unet, self.lora_unet_modules_encoder, self.lora_unet_modules_decoder, self.lora_unet_others = initialize_unet(self.args)
        # 设置 UNet 和 VAE 的 LoRA rank
        self.lora_rank_unet = self.args.lora_rank
        self.lora_rank_vae = self.args.lora_rank

        self.unet.to("cuda")
        self.vae.to("cuda")
        # 设置使用的时间步数为 999，表示最开始的噪声输入（用于 DDPM 推理）
        self.timesteps = torch.tensor([999], device="cuda").long()
        # 冻结文本编码器参数，不参与训练
        self.text_encoder.requires_grad_(False)

    # 训练模式设置
    def set_train(self):
        self.unet.train()
        self.vae.train()
        # 仅设置unet中包含 lora 的参数可训练
        for n, _p in self.unet.named_parameters():
            if "lora" in n:
                _p.requires_grad = True
        # conv_in 作为视觉输入的入口，也设置为可训练
        self.unet.conv_in.requires_grad_(True)
        # 仅设置vae中包含 lora 的参数可训练
        for n, _p in self.vae.named_parameters():
            if "lora" in n:
                _p.requires_grad = True

    #编码文本的prompt 只推理不涉及训练
    def encode_prompt(self, prompt_batch):
        prompt_embeds_list = []
        #推理模式，不计算梯度
        with torch.no_grad():
            for caption in prompt_batch:
                # 遍历batch中的每条prompt 将文本转为token ids 并固定对应的长度
                text_input_ids = self.tokenizer(
                    caption, max_length=self.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt"
                ).input_ids
                # 获取文本嵌入
                prompt_embeds = self.text_encoder(
                    text_input_ids.to(self.text_encoder.device),
                )[0]
                # 将对应生成的文本向量加入列表
                prompt_embeds_list.append(prompt_embeds)
        # 拼成对应的张量
        prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
        return prompt_embeds

    def forward(self, c_t, batch=None, args=None):
        
        # 对输入图像 c_t 编码为潜在空间表示，并缩放
        encoded_control = self.vae.encode(c_t).latent_dist.sample() * self.vae.config.scaling_factor

        # calculate prompt_embeddings and neg_prompt_embeddings
        print(batch["prompt"].shape)
        print(batch["prompt"])
        prompt_embeds = self.encode_prompt(batch["prompt"])
        neg_prompt_embeds = self.encode_prompt(batch["neg_prompt"])

        # 使用 UNet 预测噪声
        model_pred = self.unet(encoded_control, self.timesteps, encoder_hidden_states=prompt_embeds.to(torch.float32),).sample
        # 通过噪声调度器一步去噪，得到还原图像的潜在表示
        x_denoised = self.noise_scheduler.step(model_pred, self.timesteps, encoded_control, return_dict=True).prev_sample
        # 解码潜在表示，得到输出图像，并裁剪到 [-1, 1] 范围
        output_image = (self.vae.decode(x_denoised / self.vae.config.scaling_factor).sample).clamp(-1, 1)

        return output_image, x_denoised, prompt_embeds, neg_prompt_embeds

    def save_model(self, outf):
        sd = {}
        # 保存 VAE 微调模块名
        sd["vae_lora_encoder_modules"] = self.lora_vae_modules_encoder
        # 保存 Unet 微调模块名
        sd["unet_lora_encoder_modules"], sd["unet_lora_decoder_modules"], sd["unet_lora_others_modules"] =\
            self.lora_unet_modules_encoder, self.lora_unet_modules_decoder, self.lora_unet_others
        # 保存 LoRA rank 设置
        sd["rank_unet"] = self.lora_rank_unet
        sd["rank_vae"] = self.lora_rank_vae
        # 保存包含 LoRA 或 conv_in 参数的 UNet 参数
        sd["state_dict_unet"] = {k: v for k, v in self.unet.state_dict().items() if "lora" in k or "conv_in" in k}
        # 保存包含 LoRA 参数的 VAE 参数
        sd["state_dict_vae"] = {k: v for k, v in self.vae.state_dict().items() if "lora" in k}
        # 将模型保存到 outf 指定的路径
        torch.save(sd, outf)

class OSEDiff_refine(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        # 加载 tokenizer，用于将文本 prompt 编码为 token ids
        self.tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
         # 加载 CLIP 文本编码器，将 token ids 编码为嵌入向量，并放到 CUDA 上
        self.text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder").cuda()
        # 加载 DDPM 的时间步调度器，用于采样过程中的去噪
        self.noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        # 设置去噪调度器的时间步为 1（推理时用单步），放到 CUDA 上
        self.noise_scheduler.set_timesteps(1, device="cuda")
        # 将累计 alpha 参数移动到 CUDA 上
        self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.cuda()
        self.args = args

        # 初始化带 LoRA 模块的 VAE，并记录参与微调的模块名
        self.vae, self.lora_vae_modules_encoder = initialize_vae(self.args)
        # 初始化带 LoRA 模块的 UNet，同样记录模块名
        self.unet, self.lora_unet_modules_encoder, self.lora_unet_modules_decoder, self.lora_unet_others = initialize_unet(self.args)
        # 设置 UNet 和 VAE 的 LoRA rank
        self.lora_rank_unet = self.args.lora_rank
        self.lora_rank_vae = self.args.lora_rank

        self.unet.to("cuda")
        self.vae.to("cuda")
        # 设置使用的时间步数为 999，表示最开始的噪声输入（用于 DDPM 推理）
        self.timesteps = torch.tensor([999], device="cuda").long()
        # 冻结文本编码器参数，不参与训练
        self.text_encoder.requires_grad_(False)

    # 训练模式设置
    def set_train(self):
        self.unet.train()
        self.vae.train()
        # 仅设置unet中包含 lora 的参数可训练
        for n, _p in self.unet.named_parameters():
            if "lora" in n:
                _p.requires_grad = True
        # conv_in 作为视觉输入的入口，也设置为可训练
        self.unet.conv_in.requires_grad_(True)
        # 仅设置vae中包含 lora 的参数可训练
        for n, _p in self.vae.named_parameters():
            if "lora" in n:
                _p.requires_grad = True

    #编码文本的prompt 只推理不涉及训练
    def encode_prompt(self, prompt_batch):
        prompt_embeds_list = []
        #推理模式，不计算梯度
        with torch.no_grad():
            for caption in prompt_batch:
                # 遍历batch中的每条prompt 将文本转为token ids 并固定对应的长度
                text_input_ids = self.tokenizer(
                    caption, max_length=self.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt"
                ).input_ids
                # 获取文本嵌入
                prompt_embeds = self.text_encoder(
                    text_input_ids.to(self.text_encoder.device),
                )[0]
                # 将对应生成的文本向量加入列表
                prompt_embeds_list.append(prompt_embeds)
        # 拼成对应的张量
        prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
        return prompt_embeds

    def forward(self, c_t, prompt):
        
        # 对输入图像 c_t 编码为潜在空间表示，并缩放
        encoded_control = self.vae.encode(c_t).latent_dist.sample() * self.vae.config.scaling_factor

        # calculate prompt_embeddings and neg_prompt_embeddings
        prompt_embeds = self.encode_prompt(prompt)

        # 使用 UNet 预测噪声
        model_pred = self.unet(encoded_control, self.timesteps, encoder_hidden_states=prompt_embeds.to(torch.float32),).sample
        # 通过噪声调度器一步去噪，得到还原图像的潜在表示
        x_denoised = self.noise_scheduler.step(model_pred, self.timesteps, encoded_control, return_dict=True).prev_sample
        # 解码潜在表示，得到输出图像，并裁剪到 [-1, 1] 范围
        output_image = (self.vae.decode(x_denoised / self.vae.config.scaling_factor).sample).clamp(-1, 1)

        # return output_image, x_denoised, prompt_embeds, neg_prompt_embeds
        return output_image

    def save_model(self, outf):
        sd = {}
        # 保存 VAE 微调模块名
        sd["vae_lora_encoder_modules"] = self.lora_vae_modules_encoder
        # 保存 Unet 微调模块名
        sd["unet_lora_encoder_modules"], sd["unet_lora_decoder_modules"], sd["unet_lora_others_modules"] =\
            self.lora_unet_modules_encoder, self.lora_unet_modules_decoder, self.lora_unet_others
        # 保存 LoRA rank 设置
        sd["rank_unet"] = self.lora_rank_unet
        sd["rank_vae"] = self.lora_rank_vae
        # 保存包含 LoRA 或 conv_in 参数的 UNet 参数
        sd["state_dict_unet"] = {k: v for k, v in self.unet.state_dict().items() if "lora" in k or "conv_in" in k}
        # 保存包含 LoRA 参数的 VAE 参数
        sd["state_dict_vae"] = {k: v for k, v in self.vae.state_dict().items() if "lora" in k}
        # 将模型保存到 outf 指定的路径
        torch.save(sd, outf)

'''
OSEDiff_reg
构建 LoRA 注入后的 UNet（可训练）与固定 UNet（参考目标）；
通过 diff_loss 和 distribution_matching_loss 对 LoRA 模块进行训练，其中后者是一种视觉引导正则项；
CLIP 文本引导 + VAE 编码图像 + DDPM 反推机制结合，实现图像生成与优化。
作用：
在扩散模型训练过程中对 LoRA 注入模块进行正则约束（如 distribution matching），以实现更稳定、更泛化的生成行为。
更具体地说，它服务于 训练阶段，通过两种方式约束更新分支（unet_update）：
diff_loss()：让 unet_update 模拟扩散噪声的基本学习能力（MSE Loss）
distribution_matching_loss()：借助冻结的 unet_fix（固定预训练模型）来引导 unet_update 的行为与预期保持一致，起到类似 VSD-style 的 KL 正则效果。
'''

class OSEDiff_reg(torch.nn.Module):
    def __init__(self, args, accelerator):
        super().__init__() 

        # 初始化 tokenizer、CLIP 文本编码器、DDPM 噪声调度器
        self.tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="text_encoder")
        self.noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        self.args = args

        # 根据加速器设置权重精度类型（支持 fp16 / bf16）
        weight_dtype = torch.float32
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16
        self.weight_dtype = weight_dtype

        # 加载预训练的AutoencoderKL/UNet2DConditionModel/以及UNET LoRA
        self.vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae")
        self.unet_fix = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet")
        self.unet_update, self.lora_unet_modules_encoder, self.lora_unet_modules_decoder, self.lora_unet_others =\
                initialize_unet(args)

        # 将模型加载到加速器设备，并设置权重精度
        self.text_encoder.to(accelerator.device, dtype=weight_dtype)
        self.unet_fix.to(accelerator.device, dtype=weight_dtype)
        self.unet_update.to(accelerator.device)
        self.vae.to(accelerator.device)
        
        # 设置冻结参数：不对 text encoder / vae / 固定 UNet 更新梯度
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.unet_fix.requires_grad_(False)

    def set_train(self):
        # 设置微调 UNet 为训练模式，仅更新 LoRA 层
        self.unet_update.train()
        for n, _p in self.unet_update.named_parameters():
            if "lora" in n:
                _p.requires_grad = True

    def diff_loss(self, latents, prompt_embeds, args):
        # 计算 LoRA UNet 的 MSE 噪声预测损失
        latents, prompt_embeds = latents.detach(), prompt_embeds.detach()
        noise = torch.randn_like(latents) # 添加高斯噪声
        bsz = latents.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps) # 生成带噪图像

        # LoRA UNet 预测噪声
        noise_pred = self.unet_update(
        noisy_latents,
        timestep=timesteps,
        encoder_hidden_states=prompt_embeds,
        ).sample

        # 计算真实噪声与预测噪声之间的mse插值
        loss_d = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
        
        return loss_d

    def eps_to_mu(self, scheduler, model_output, sample, timesteps):
        # 将 UNet 输出的 epsilon（噪声）还原为原始图像 x0（用于 distribution matching loss）
        alphas_cumprod = scheduler.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)
        # 获取时间步对应的 alpha
        alpha_prod_t = alphas_cumprod[timesteps]
        while len(alpha_prod_t.shape) < len(sample.shape):
            alpha_prod_t = alpha_prod_t.unsqueeze(-1)
        beta_prod_t = 1 - alpha_prod_t
        # 反推 x0 的标准化公式
        pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
        return pred_original_sample

    def distribution_matching_loss(self, latents, prompt_embeds, neg_prompt_embeds, args):
        # 计算 LoRA UNet 与固定 UNet 在 x0 预测上的分布匹配损失（inspired by VSD）

        bsz = latents.shape[0]
        timesteps = torch.randint(20, 980, (bsz,), device=latents.device).long()
        noise = torch.randn_like(latents)
        # 加噪器
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        with torch.no_grad():
            # 用更新后的 UNet（带 LoRA）预测噪声
            noise_pred_update = self.unet_update(
                noisy_latents,
                timestep=timesteps,
                encoder_hidden_states=prompt_embeds.float(),
                ).sample
            # 并反推 x0
            x0_pred_update = self.eps_to_mu(self.noise_scheduler, noise_pred_update, noisy_latents, timesteps)

            # 构造条件和无条件输入（neg + pos）用于固定 UNet 推理
            noisy_latents_input = torch.cat([noisy_latents] * 2)
            timesteps_input = torch.cat([timesteps] * 2)
            prompt_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)

            # 固定 UNet 预测噪声
            noise_pred_fix = self.unet_fix(
                noisy_latents_input.to(dtype=self.weight_dtype),
                timestep=timesteps_input,
                encoder_hidden_states=prompt_embeds.to(dtype=self.weight_dtype),
                ).sample
            
            # 使用 CFG 对无条件和条件噪声进行合成（classifier-free guidance）
            noise_pred_uncond, noise_pred_text = noise_pred_fix.chunk(2)
            noise_pred_fix = noise_pred_uncond + args.cfg_vsd * (noise_pred_text - noise_pred_uncond)
            noise_pred_fix.to(dtype=torch.float32)

            # 固定 UNet 反推预测的 x0
            x0_pred_fix = self.eps_to_mu(self.noise_scheduler, noise_pred_fix, noisy_latents, timesteps)

        # 使用 abs 差值估计 gradient scale，抑制数值不稳定
        weighting_factor = torch.abs(latents - x0_pred_fix).mean(dim=[1, 2, 3], keepdim=True)

        # 计算更新 UNet 与固定 UNet 的 x0 差异，并构造伪梯度项
        grad = (x0_pred_update - x0_pred_fix) / weighting_factor

        # VSD 风格正则项：鼓励更新 UNet 的预测靠近固定 UNet
        loss = F.mse_loss(latents, (latents - grad).detach())

        return loss

class OSEDiff_test(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        # 推理时 可设置设备为gpu还是cpu
        self.device =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        #加载文本prompt生成token id，clip文本编码器，ddpm扩散调度器，VAEKL, UNET中心结构
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="text_encoder")
        self.noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        self.noise_scheduler.set_timesteps(1, device="cuda")
        self.vae = AutoencoderKL.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="unet")

        # vae tile
        # 初始化带 tile 功能的 VAE（支持大图切块处理）
        self._init_tiled_vae(encoder_tile_size=args.vae_encoder_tiled_size, decoder_tile_size=args.vae_decoder_tiled_size)

        # 设置混合精度（fp16 / fp32）
        self.weight_dtype = torch.float32
        if args.mixed_precision == "fp16":
            self.weight_dtype = torch.float16

        # 加载 osediff 模型权重（包括 LoRA 参数）
        print(args.osediff_path)
        osediff = torch.load(args.osediff_path)['diff_refiner']
        self.load_ckpt(osediff)

        # merge lora
        # 是否合并并卸载 LoRA 模块（直接合并参数后不再需要 adapter 结构）
        # if self.args.merge_and_unload_lora:
        #     print(f'===> MERGE LORA <===')
        #     self.vae = self.vae.merge_and_unload()
        #     self.unet = self.unet.merge_and_unload()

        # 模型加载至gpu上
        self.unet.to("cuda", dtype=self.weight_dtype)
        self.vae.to("cuda", dtype=self.weight_dtype)
        self.text_encoder.to("cuda", dtype=self.weight_dtype)
        self.timesteps = torch.tensor([999], device="cuda").long()  # 设置用于扩散模型推理的 timestep
        # 将预计算的 alpha 累积系数移到 GPU（用于调度器中的采样）
        self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.cuda()


    def load_ckpt(self, model):
        # load unet lora
        # 加载 UNet 的多个 LoRA 分支配置
        lora_conf_encoder = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_encoder_modules"])
        lora_conf_decoder = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_decoder_modules"])
        lora_conf_others = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_others_modules"])
        # 为 UNet 添加多个 adapter
        self.unet.add_adapter(lora_conf_encoder, adapter_name="default_encoder")
        self.unet.add_adapter(lora_conf_decoder, adapter_name="default_decoder")
        self.unet.add_adapter(lora_conf_others, adapter_name="default_others")
        # 将保存的 LoRA 参数加载进 UNet（只加载 lora 层和 conv_in）
        for n, p in self.unet.named_parameters():
            if "lora" in n or "conv_in" in n:
                p.data.copy_(model["state_dict_unet"][n])
        # 启用所有 adapter
        self.unet.set_adapter(["default_encoder", "default_decoder", "default_others"])

        # 同理设置VAE的LoRA配置和参数
        vae_lora_conf_encoder = LoraConfig(r=model["rank_vae"], init_lora_weights="gaussian", target_modules=model["vae_lora_encoder_modules"])
        self.vae.add_adapter(vae_lora_conf_encoder, adapter_name="default_encoder")
        for n, p in self.vae.named_parameters():
            if "lora" in n:
                p.data.copy_(model["state_dict_vae"][n])
        self.vae.set_adapter(['default_encoder'])

    # def encode_prompt(self, prompt_batch):
    #     # 对一批文本 prompt 编码成 embedding 向量 分patch生成固定长度，再整合成一个大的张量
    #     prompt_embeds_list = []
    #     with torch.no_grad():
    #         for caption in prompt_batch:
    #             # 加载文本prompt生成token id
    #             text_input_ids = self.tokenizer(
    #                 caption, max_length=self.tokenizer.model_max_length,
    #                 padding="max_length", truncation=True, return_tensors="pt"
    #             ).input_ids
    #             # token id 通过clip生成对应向量
    #             prompt_embeds = self.text_encoder(
    #                 text_input_ids.to(self.text_encoder.device),
    #             )[0]
    #             prompt_embeds_list.append(prompt_embeds)
    #     prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
    #     return prompt_embeds

    def encode_prompt(self, prompt_batch):
        # 对一批文本 prompt 编码成 embedding 向量 分patch生成固定长度，再整合成一个大的张量
        prompt_embeds_list = []
        with torch.no_grad():
            for caption in prompt_batch:
                # 加载文本prompt生成token id
                text_input_ids = self.tokenizer(
                    caption, max_length=self.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt"
                ).input_ids
                # token id 通过clip生成对应向量
                prompt_embeds = self.text_encoder(
                    text_input_ids.to(self.text_encoder.device),
                )[0]
                prompt_embeds_list.append(prompt_embeds)
        prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
        return prompt_embeds

    # @perfcount
    @torch.no_grad() #推理阶段 无梯度更新
    def forward(self, lq, prompt):
        # 编码 prompt -- id --- clip feature
        prompt_embeds = self.encode_prompt([prompt])
        # print(prompt_embeds.shape) # torch.Size([1, 77, 1024])
        # lq_fig to latent feature
        lq_latent = self.vae.encode(lq.to(self.weight_dtype)).latent_dist.sample() * self.vae.config.scaling_factor
        ## add tile function
        _, _, h, w = lq_latent.size()
        tile_size, tile_overlap = (self.args.latent_tiled_size, self.args.latent_tiled_overlap)
        # 如果图像较小，不需要 tile，直接前向预测
        if h * w <= tile_size * tile_size:
            # print(f"[Tiled Latent]: the input size is tiny and unnecessary to tile.")
            model_pred = self.unet(lq_latent, self.timesteps, encoder_hidden_states=prompt_embeds).sample
        # 如果图像太大
        else:
            print(f"[Tiled Latent]: the input size is {lq.shape[-2]}x{lq.shape[-1]}, need to tiled")
            # 创建 Gaussian 权重 mask（后续用于拼接）
            tile_weights = self._gaussian_weights(tile_size, tile_size, 1)
            tile_size = min(tile_size, min(h, w))
            tile_weights = self._gaussian_weights(tile_size, tile_size, 1)

            # 计算 tile 网格的行数
            grid_rows = 0
            cur_x = 0
            while cur_x < lq_latent.size(-1):
                cur_x = max(grid_rows * tile_size-tile_overlap * grid_rows, 0)+tile_size
                grid_rows += 1

            # 计算 tile 网格的列数
            grid_cols = 0
            cur_y = 0
            while cur_y < lq_latent.size(-2):
                cur_y = max(grid_cols * tile_size-tile_overlap * grid_cols, 0)+tile_size
                grid_cols += 1

            input_list = [] # 计算 tile 网格的列数
            noise_preds = [] # 存放所有 tile 的预测结果
            for row in range(grid_rows):
                noise_preds_row = []
                for col in range(grid_cols):
                    if col < grid_cols-1 or row < grid_rows-1:
                        # extract tile from input image
                        ofs_x = max(row * tile_size-tile_overlap * row, 0)
                        ofs_y = max(col * tile_size-tile_overlap * col, 0)
                        # input tile area on total image
                    if row == grid_rows-1:
                        ofs_x = w - tile_size
                    if col == grid_cols-1:
                        ofs_y = h - tile_size

                    input_start_x = ofs_x
                    input_end_x = ofs_x + tile_size
                    input_start_y = ofs_y
                    input_end_y = ofs_y + tile_size

                    # input tile dimensions
                    input_tile = lq_latent[:, :, input_start_y:input_end_y, input_start_x:input_end_x]
                    input_list.append(input_tile)

                    # 每处理完一行或一列，进行一次模型预测
                    if len(input_list) == 1 or col == grid_cols-1:
                        input_list_t = torch.cat(input_list, dim=0)
                        # predict the noise residual
                        model_out = self.unet(input_list_t, self.timesteps, encoder_hidden_states=prompt_embeds.to(self.weight_dtype),).sample
                        input_list = []
                    noise_preds.append(model_out)

            # Stitch noise predictions for all tiles
            # 汇总预测结果到完整图像
            noise_pred = torch.zeros(lq_latent.shape, device=lq_latent.device)
            contributors = torch.zeros(lq_latent.shape, device=lq_latent.device)
            # Add each tile contribution to overall latents
            for row in range(grid_rows):
                for col in range(grid_cols):
                    if col < grid_cols-1 or row < grid_rows-1:
                        # extract tile from input image
                        ofs_x = max(row * tile_size-tile_overlap * row, 0)
                        ofs_y = max(col * tile_size-tile_overlap * col, 0)
                        # input tile area on total image
                    if row == grid_rows-1:
                        ofs_x = w - tile_size
                    if col == grid_cols-1:
                        ofs_y = h - tile_size

                    input_start_x = ofs_x
                    input_end_x = ofs_x + tile_size
                    input_start_y = ofs_y
                    input_end_y = ofs_y + tile_size

                    noise_pred[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += noise_preds[row*grid_cols + col] * tile_weights
                    contributors[:, :, input_start_y:input_end_y, input_start_x:input_end_x] += tile_weights
            # Average overlapping areas with more than 1 contributor
            # 重叠区域做平均
            noise_pred /= contributors
            model_pred = noise_pred

        # 执行一次 denoising step 得到去噪 latent
        x_denoised = self.noise_scheduler.step(model_pred, self.timesteps, lq_latent, return_dict=True).prev_sample
        # 解码为图像并做值域限制
        output_image = (self.vae.decode(x_denoised.to(self.weight_dtype) / self.vae.config.scaling_factor).sample).clamp(-1, 1)

        return output_image

    def _init_tiled_vae(self,
            encoder_tile_size = 256,
            decoder_tile_size = 256,
            fast_decoder = False,
            fast_encoder = False,
            color_fix = False,
            vae_to_gpu = True):
        # save original forward (only once)
        # 覆盖 encoder 和 decoder 的 forward 函数，加入 tile 处理逻辑
        if not hasattr(self.vae.encoder, 'original_forward'):
            setattr(self.vae.encoder, 'original_forward', self.vae.encoder.forward)
        if not hasattr(self.vae.decoder, 'original_forward'):
            setattr(self.vae.decoder, 'original_forward', self.vae.decoder.forward)

        encoder = self.vae.encoder
        decoder = self.vae.decoder

        self.vae.encoder.forward = VAEHook(
            encoder, encoder_tile_size, is_decoder=False, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)
        self.vae.decoder.forward = VAEHook(
            decoder, decoder_tile_size, is_decoder=True, fast_decoder=fast_decoder, fast_encoder=fast_encoder, color_fix=color_fix, to_gpu=vae_to_gpu)

    def _gaussian_weights(self, tile_width, tile_height, nbatches):
        """Generates a gaussian mask of weights for tile contributions"""
        """生成每个 tile 的高斯权重 mask"""
        from numpy import pi, exp, sqrt
        import numpy as np

        latent_width = tile_width
        latent_height = tile_height

        var = 0.01
        midpoint = (latent_width - 1) / 2  # -1 because index goes from 0 to latent_width - 1
        x_probs = [exp(-(x-midpoint)*(x-midpoint)/(latent_width*latent_width)/(2*var)) / sqrt(2*pi*var) for x in range(latent_width)]
        midpoint = latent_height / 2
        y_probs = [exp(-(y-midpoint)*(y-midpoint)/(latent_height*latent_height)/(2*var)) / sqrt(2*pi*var) for y in range(latent_height)]

        weights = np.outer(y_probs, x_probs)
        return torch.tile(torch.tensor(weights, device=self.device), (nbatches, self.unet.config.in_channels, 1, 1))

'''
整体和前面一致，初始化 lora定义 prompt生成
Input LQ image → VAE.encode → latent 
+ prompt → text encoder → prompt embeddings 
→ UNet 预测噪声 → DDPM 逆扩散 → latent 去噪 
→ VAE.decode → 高质量图像输出

因为是计算推理时间，去除了前面的tile过程
'''

class OSEDiff_inference_time(torch.nn.Module):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.device =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="text_encoder")
        self.noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
        self.noise_scheduler.set_timesteps(1, device="cuda")
        self.vae = AutoencoderKL.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(self.args.pretrained_model_name_or_path, subfolder="unet")

        self.weight_dtype = torch.float32
        if args.mixed_precision == "fp16":
            self.weight_dtype = torch.float16

        osediff = torch.load(args.osediff_path)
        self.load_ckpt(osediff)

        # merge lora
        if self.args.merge_and_unload_lora:
            print(f'===> MERGE LORA <===')
            self.vae = self.vae.merge_and_unload()
            self.unet = self.unet.merge_and_unload()

        self.unet.to("cuda", dtype=self.weight_dtype)
        self.vae.to("cuda", dtype=self.weight_dtype)
        self.text_encoder.to("cuda", dtype=self.weight_dtype)
        self.timesteps = torch.tensor([999], device="cuda").long() 
        self.noise_scheduler.alphas_cumprod = self.noise_scheduler.alphas_cumprod.cuda()

        

    def load_ckpt(self, model):
        # load unet lora
        lora_conf_encoder = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_encoder_modules"])
        lora_conf_decoder = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_decoder_modules"])
        lora_conf_others = LoraConfig(r=model["rank_unet"], init_lora_weights="gaussian", target_modules=model["unet_lora_others_modules"])
        self.unet.add_adapter(lora_conf_encoder, adapter_name="default_encoder")
        self.unet.add_adapter(lora_conf_decoder, adapter_name="default_decoder")
        self.unet.add_adapter(lora_conf_others, adapter_name="default_others")
        for n, p in self.unet.named_parameters():
            if "lora" in n or "conv_in" in n:
                p.data.copy_(model["state_dict_unet"][n])
        self.unet.set_adapter(["default_encoder", "default_decoder", "default_others"])

        # load vae lora
        vae_lora_conf_encoder = LoraConfig(r=model["rank_vae"], init_lora_weights="gaussian", target_modules=model["vae_lora_encoder_modules"])
        self.vae.add_adapter(vae_lora_conf_encoder, adapter_name="default_encoder")
        for n, p in self.vae.named_parameters():
            if "lora" in n:
                p.data.copy_(model["state_dict_vae"][n])
        self.vae.set_adapter(['default_encoder'])

    def encode_prompt(self, prompt_batch):
        prompt_embeds_list = []
        with torch.no_grad():
            for caption in prompt_batch:
                text_input_ids = self.tokenizer(
                    caption, max_length=self.tokenizer.model_max_length,
                    padding="max_length", truncation=True, return_tensors="pt"
                ).input_ids
                prompt_embeds = self.text_encoder(
                    text_input_ids.to(self.text_encoder.device),
                )[0]
                prompt_embeds_list.append(prompt_embeds)
        prompt_embeds = torch.concat(prompt_embeds_list, dim=0)
        return prompt_embeds

    # @torch.no_grad()
    # def forward(self, lq, prompt):
        
    #     prompt_embeds = self.encode_prompt([prompt])
    #     lq_latent = self.vae.encode(lq.to(self.weight_dtype)).latent_dist.sample() * self.vae.config.scaling_factor
    #     model_pred = self.unet(lq_latent, self.timesteps, encoder_hidden_states=prompt_embeds).sample
    #     x_denoised = self.noise_scheduler.step(model_pred, self.timesteps, lq_latent, return_dict=True).prev_sample
    #     output_image = (self.vae.decode(x_denoised.to(self.weight_dtype) / self.vae.config.scaling_factor).sample).clamp(-1, 1)

    #     return output_image
    
    '''
        Input LQ image → VAE.encode → latent 
        + prompt → text encoder → prompt embeddings 
        → UNet 预测噪声 → DDPM 逆扩散 → latent 去噪 
        → VAE.decode → 高质量图像输出
    '''
    
    @torch.no_grad()  # 禁用梯度计算，节省显存，适用于推理阶段
    def forward(self, lq, prompt):
        # 1. 编码文本提示（prompt）为向量表示，用于条件生成
        prompt_embeds = self.encode_prompt([prompt])

        # 2. 使用 VAE 编码低质量图像 lq，获取其潜变量 latent 表示
        lq_latent = self.vae.encode(lq.to(self.weight_dtype)).latent_dist.sample() * self.vae.config.scaling_factor
        #    - lq.to(self.weight_dtype): 根据精度（fp16/fp32）转换图像数据类型
        #    - .encode(...)：VAE 前向编码器输出一个高斯分布（mean, std）
        #    - .latent_dist.sample(): 从该高斯分布中采样一个 latent 向量
        #    - * scaling_factor：VAE 中为稳定训练引入的缩放因子

        # 3. 使用 UNet 进行条件预测，输入为 lq_latent 和 text prompt 的 embedding
        model_pred = self.unet(
            lq_latent,                      # 输入 noisy latent
            self.timesteps,                # 当前时间步（这里为 999，即最大时间步）
            encoder_hidden_states=prompt_embeds  # 文本条件引导
        ).sample                          # UNet 返回预测的噪声（ε）

        # 4. 通过 DDPM scheduler 的逆扩散一步函数，对 lq_latent 做一步 denoise
        x_denoised = self.noise_scheduler.step(
            model_pred,              # UNet 预测的噪声
            self.timesteps,          # 当前时间步
            lq_latent,               # 输入 latent（作为 noisy latent x_t）
            return_dict=True
        ).prev_sample                # 获取一步去噪后的 latent 表示 x_{t-1}

        # 5. 使用 VAE 解码器将去噪后的 latent 转换为图像空间
        output_image = (
            self.vae.decode(x_denoised.to(self.weight_dtype) / self.vae.config.scaling_factor).sample
        ).clamp(-1, 1)  # 输出值限制在 [-1, 1] 范围内，符合图像分布约定

        return output_image  # 返回最终图像

