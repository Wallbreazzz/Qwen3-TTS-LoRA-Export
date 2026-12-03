# Qwen3-TTS Base · LoRA 权重合并

将选定的 LoRA checkpoint 合入训练时使用的 Qwen3-TTS-12Hz-1.7B-Base，导出可供 vLLM-Omni 独立加载的完整模型目录。每个 checkpoint 单独导出一次。

## 在微调容器中合并

将本仓库的 merge_lora.py 放入微调容器。可在联网环境下载后传入，合并过程离线运行，使用 CPU、Python 3.9+、PyTorch 和 safetensors。预留足够内存加载最大权重分片，并在持久化卷上预留至少一份完整模型的空间。

```bash
python3 merge_lora.py \
  --base-model /opt/models/qwen3-tts \
  --adapter /outputs/run-1/checkpoint-update-70 \
  --output /outputs/Qwen3-TTS-Merged
```

- `--base-model` 指向训练时的原始底模目录。请核实权重版本，脚本无法仅凭形状识别同架构的不同版本。目录应包含原始 safetensors 权重、配置、文本分词器和完整的 speech_tokenizer 子目录。
- `--adapter` 指向包含 adapter_config.json 和 adapter_model.safetensors 的目录。示例中的第 70 步可替换为实际试听选定的检查点。
- `--output` 指向两个输入目录之外、尚未创建的新目录。请保留原始底模和 checkpoint，以便重新导出或续训。

适用范围为本方案的标准 PEFT LoRA，目标层为 q_proj 和 v_proj，bias 为 none。支持单文件和带索引的分片 safetensors。脚本以 FP32 计算 W + (alpha/r) × BA，再按底模原精度保存并回读核对。BF16 舍入及生成采样可能导致听感差异。

成功时终端打印 Exported、合并层数、实际变化层数和输出路径。已验证的 1.7B 示例中 66 个投影层均发生变化。导出目录内应有完整模型权重、配置、分词器和 speech_tokenizer。

## 在 vLLM-Omni 容器中部署

将整个导出目录复制或挂载到推理容器，下面假设其路径为 /models/Qwen3-TTS-Merged。沿用已能运行原始 Base 的环境及卡号映射。将一段已授权的参考录音放到容器内 /inputs/reference.wav。示例使用单张昇腾卡，按实际分配调整卡号。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
vllm-omni serve /models/Qwen3-TTS-Merged --omni \
  --host 127.0.0.1 --port 18888 \
  --allowed-local-media-path /inputs
```

服务就绪后，在同一推理容器的另一个终端执行。模型仍使用 Base 语音克隆模式，参考音频提供说话人信息。下面仅提取说话人向量。

```bash
curl -fS http://127.0.0.1:18888/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"您希望今天下午办理，还是等明天确认以后再办理呢？","task_type":"Base","ref_audio":"file:///inputs/reference.wav","x_vector_only_mode":true,"language":"Auto","seed":44,"response_format":"wav"}' \
  --output merged.wav
```

确认服务日志显示导出目录，接口返回 HTTP 200，并试听 merged.wav 的内容、音色和语调。上述接口在单卡昇腾环境完成过中文生成验证。不同版本的启动入口可能有差异，可沿用原 Base 服务命令并替换模型目录。

## 常见问题

- 输出目录已存在时，使用另一个新路径。
- 出现 KeyError、Unmatched keys 或形状错误时，核对底模、目标层和 adapter 文件是否配套。请勿跳过未匹配的层。
- 缺少语音分词器或权重分片时，补齐原始底模目录后重新导出。
- 若参考音频无法读取，检查推理容器内文件路径和允许访问的媒体目录。
