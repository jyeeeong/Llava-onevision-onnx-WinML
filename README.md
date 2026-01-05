# Llava-OneVision ONNX Runtime (WindowsML EP) Demo

C# demo that runs Llava-OneVision exported as ONNX (vision_encoder / embed_tokens / decoder_model_merged) using ONNX Runtime on Windows.
- Vision/Embed: EP selection policy prefers GPU
- Decoder: forced to CPU EP for stability
- Greedy decoding with past-key-values (KV cache)

## Requirements
- Windows 11
- .NET 8 SDK
- Visual Studio 2022 (optional)
- Microsoft.WindowsAppSDK (Bootstrap)
- Microsoft.ML.OnnxRuntime
- Microsoft.Windows.AI.MachineLearning (ExecutionProviderCatalog)
- Tokenizers.HuggingFace.Tokenizer

## Model files (not included)
Place the following files locally (DO NOT commit to Git):
- vision_encoder.onnx
- embed_tokens.onnx
- decoder_model_merged.onnx
- tokenizer.json (or compatible tokenizer)
- prompt_caption_ids.txt (token ids including <image> token)

## Run
Edit the paths in code (or pass via args if you modify it):
- baseDir: directory containing ONNX/tokenizer/prompt
- imagePath: image file path

Then run:
```bash
dotnet run --project src/LlavaWinMLDemo/LlavaWinMLDemo.csproj
