using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Windows.AI.MachineLearning;
using Microsoft.Windows.ApplicationModel.DynamicDependency; // Bootstrap
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Tokenizers.HuggingFace.Tokenizer;
using Windows.Graphics.Imaging;
using Windows.Storage;
using Windows.Storage.Streams;
using System.Runtime.InteropServices.WindowsRuntime;

namespace LlavaWinMLDemo
{
    internal class Program
    {
        static async Task Main(string[] args)
        {
            // 최신 WindowsML EP 등록을 위해 필요
            Bootstrap.Initialize(0x00010008);

            string baseDir = @"E:\Llava-onevision-onnx\Llava-ov\Llava-ov\final\";
            string visionPath = Path.Combine(baseDir, "vision_encoder.onnx");
            string embedPath = Path.Combine(baseDir, "embed_tokens.onnx");
            string decoderPath = Path.Combine(baseDir, "decoder_model_merged.onnx");

            // tokenizer
            string tokenizerPath = Path.Combine(baseDir, "tokenizer.json");
            var tokenizer = Tokenizer.FromFile(tokenizerPath);

            // prompt ids
            long[] promptIds = LoadIdsFromTxt(Path.Combine(baseDir, "prompt_caption_ids.txt"));

            // image
            var bitmap = await LoadImageAsync(@"E:\Llava-onevision-onnx\test\sample.jpg");

            const long IMAGE_TOKEN_ID = 151646;
            long eosTokenId = 151645;
            long padTokenId = 151643;

            using var engine = await LlavaOneVisionEngine.CreateAsync(visionPath, embedPath, decoderPath);

            List<long> genIds = await engine.GenerateTokenIdsAsync(
                bitmap,
                promptIds,
                imageTokenId: IMAGE_TOKEN_ID,
                maxNewTokens: 128,
                eosTokenId: eosTokenId
            );

            genIds = TrimAfterEosPad(genIds, eosTokenId, padTokenId);

            // Decode
            string text = tokenizer.Decode(
                genIds.Select(x => (uint)x),
                skipSpecialTokens: true
            );

            Console.WriteLine("=== OUTPUT TEXT ===");
            Console.WriteLine(text);

            bitmap.Dispose();
        }

        static List<long> TrimAfterEosPad(List<long> ids, long eos, long pad)
        {
            int cut = ids.Count;
            for (int i = 0; i < ids.Count; i++)
            {
                if (ids[i] == eos || ids[i] == pad)
                {
                    cut = i;
                    break;
                }
            }
            return ids.Take(cut).ToList();
        }

        static long[] LoadIdsFromTxt(string path)
        {
            var parts = File.ReadAllText(path)
                .Split(new[] { ' ', '\t', '\r', '\n', ',' }, StringSplitOptions.RemoveEmptyEntries);
            return parts.Select(long.Parse).ToArray();
        }

        static async Task<SoftwareBitmap> LoadImageAsync(string absolutePath)
        {
            StorageFile file = await StorageFile.GetFileFromPathAsync(absolutePath);
            using IRandomAccessStream stream = await file.OpenAsync(FileAccessMode.Read);

            BitmapDecoder decoder = await BitmapDecoder.CreateAsync(stream);
            SoftwareBitmap sb = await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);

            if (sb.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
            {
                var converted = SoftwareBitmap.Convert(sb, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);
                sb.Dispose();
                sb = converted;
            }
            return sb;
        }
    }

    public sealed class LlavaOneVisionEngine : IDisposable
    {
        private readonly InferenceSession _vision;
        private readonly InferenceSession _embed;
        private readonly InferenceSession _decoder;

        private LlavaOneVisionEngine(InferenceSession vision, InferenceSession embed, InferenceSession decoder)
        {
            _vision = vision;
            _embed = embed;
            _decoder = decoder;
        }

        public static async Task<LlavaOneVisionEngine> CreateAsync(string visionPath, string embedPath, string decoderPath)
        {
            // ORT Env
            EnvironmentCreationOptions envOptions = new()
            {
                logId = "LlavaOneVision",
                logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
            };
            _ = OrtEnv.CreateInstanceWithOptions(ref envOptions);

            // WindowsML EP 준비 + 등록
            var catalog = ExecutionProviderCatalog.GetDefault();
            await catalog.EnsureAndRegisterCertifiedAsync();

            // SessionOptions
            // vision/embed는 policy로 (원하면 GPU)
            var soVision = new SessionOptions();
            soVision.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

            var soEmbed = new SessionOptions();
            soEmbed.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

            // decoder는 안정성: CPU 고정 (OpenVINO 등으로 안 붙게)
            var soDecoder = new SessionOptions();
            soDecoder.AppendExecutionProvider_CPU(0);
            //soVision.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE;
            //soEmbed.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE;
            //soDecoder.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE;

            //var providers = OrtEnv.Instance().GetAvailableProviders();
            //Console.WriteLine("=== Available ORT Providers ===");
            //foreach (var p in providers) Console.WriteLine(p);

            // (선택) 최적화가 의심되면 아래로 낮춰서 확인 가능
            // soDecoder.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;

            var vision = new InferenceSession(visionPath, soVision);
            var embed = new InferenceSession(embedPath, soEmbed);
            var decoder = new InferenceSession(decoderPath, soDecoder);

            DumpOrtIO(vision, "vision");
            DumpOrtIO(embed, "embed");
            DumpOrtIO(decoder, "decoder");

            return new LlavaOneVisionEngine(vision, embed, decoder);
        }

        public async Task<List<long>> GenerateTokenIdsAsync(
            SoftwareBitmap bmp,
            long[] promptIds,
            long imageTokenId,
            int maxNewTokens,
            long eosTokenId)
        {
            DenseTensor<float> pixelValues = SoftwareBitmapToPixelValues(bmp, 384, 384);
            DenseTensor<float> imageFeatures = RunVision(pixelValues);
            DenseTensor<float> textEmbeds = RunEmbed(promptIds);

            var (mmEmbeds, attnMask, posIds) = BuildMultimodalInputs(
                promptIds, textEmbeds, imageFeatures, imageTokenId
            );

            List<long> gen = await GreedyDecodeWithPastAsync(
                mmEmbeds, attnMask, posIds, maxNewTokens, eosTokenId
            );

            return gen;
        }

        // ------------------------------
        // Vision / Embed
        // ------------------------------

        private DenseTensor<float> RunVision(DenseTensor<float> pixelValues)
        {
            string inputName = _vision.InputMetadata.Keys.First(); // pixel_values
            using var results = _vision.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor(inputName, pixelValues)
            });

            string outName = _vision.OutputMetadata.Keys.First(); // image_features
            return CopyToDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
        }

        private DenseTensor<float> RunEmbed(long[] inputIds)
        {
            string inputName = _embed.InputMetadata.Keys.First(); // input_ids
            var idsTensor = new DenseTensor<long>(new[] { 1, inputIds.Length });
            for (int i = 0; i < inputIds.Length; i++) idsTensor[0, i] = inputIds[i];

            using var results = _embed.Run(new[]
            {
                NamedOnnxValue.CreateFromTensor(inputName, idsTensor)
            });

            string outName = _embed.OutputMetadata.Keys.First(); // inputs_embeds
            return CopyToDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
        }

        // ------------------------------
        // Fusion
        // ------------------------------

        private static (DenseTensor<float> inputsEmbeds, DenseTensor<long> attentionMask, DenseTensor<long> positionIds)
            BuildMultimodalInputs(long[] promptIds, DenseTensor<float> textEmbeds, DenseTensor<float> imageFeatures, long imageTokenId)
        {
            int S = textEmbeds.Dimensions[1];
            int D = textEmbeds.Dimensions[2];
            int N = imageFeatures.Dimensions[1];

            int imgPos = Array.IndexOf(promptIds, imageTokenId);
            if (imgPos < 0)
                throw new InvalidOperationException($"promptIds에 image_token_id({imageTokenId})가 없습니다.");

            int newS = S - 1 + N;
            var mm = new DenseTensor<float>(new[] { 1, newS, D });

            int dst = 0;

            // before <image>
            for (int j = 0; j < imgPos; j++, dst++)
                for (int k = 0; k < D; k++)
                    mm[0, dst, k] = textEmbeds[0, j, k];

            // image features
            for (int n = 0; n < N; n++, dst++)
                for (int k = 0; k < D; k++)
                    mm[0, dst, k] = imageFeatures[0, n, k];

            // after <image> (skip that token)
            for (int j = imgPos + 1; j < S; j++, dst++)
                for (int k = 0; k < D; k++)
                    mm[0, dst, k] = textEmbeds[0, j, k];

            var attn = new DenseTensor<long>(new[] { 1, newS });
            var pos = new DenseTensor<long>(new[] { 1, newS });
            for (int i = 0; i < newS; i++)
            {
                attn[0, i] = 1;
                pos[0, i] = i;
            }

            return (mm, attn, pos);
        }

        // ------------------------------
        // Decoder (Greedy + Past)
        // ------------------------------

        private async Task<List<long>> GreedyDecodeWithPastAsync(
            DenseTensor<float> initialInputsEmbeds,
            DenseTensor<long> initialAttentionMask,
            DenseTensor<long> initialPositionIds,
            int maxNewTokens,
            long eosTokenId)
        {
            var generated = new List<long>();

            // ✅ past는 “실제 텐서”로 생성
            var past = CreateEmptyPastForDecoder(pastLen: 0);

            // step0
            var (logits0, present0) = RunDecoder(initialInputsEmbeds, initialAttentionMask, initialPositionIds, past);

            long nextId = ArgMaxLastToken(logits0);
            generated.Add(nextId);
            if (nextId == eosTokenId) return generated;

            past = present0;

            int curLen = initialAttentionMask.Dimensions[1];
            var attnList = new List<long>(Enumerable.Repeat(1L, curLen));
            long nextPos = curLen;

            for (int step = 1; step < maxNewTokens; step++)
            {
                var oneEmbed = RunEmbed(new[] { nextId }); // [1,1,D]

                attnList.Add(1);
                curLen += 1;

                var attnTensor = new DenseTensor<long>(new[] { 1, curLen });
                for (int i = 0; i < curLen; i++) attnTensor[0, i] = attnList[i];

                var posTensor = new DenseTensor<long>(new[] { 1, 1 });
                posTensor[0, 0] = nextPos++;

                var (logits, present) = RunDecoder(oneEmbed, attnTensor, posTensor, past);

                nextId = ArgMaxLastToken(logits);
                generated.Add(nextId);

                if (nextId == eosTokenId) break;
                past = present;
            }

            await Task.CompletedTask;
            return generated;
        }

        private (DenseTensor<float> logits, Dictionary<string, DenseTensor<float>> present) RunDecoder(
            DenseTensor<float> inputsEmbeds,
            DenseTensor<long> attentionMask,
            DenseTensor<long> positionIds,
            Dictionary<string, DenseTensor<float>> pastKVs)
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(RequireInput(_decoder, "inputs_embeds"), inputsEmbeds),
                NamedOnnxValue.CreateFromTensor(RequireInput(_decoder, "attention_mask"), attentionMask),
                NamedOnnxValue.CreateFromTensor(RequireInput(_decoder, "position_ids"), positionIds),
            };

            foreach (var kv in pastKVs)
                inputs.Add(NamedOnnxValue.CreateFromTensor(kv.Key, kv.Value));

            using var results = _decoder.Run(inputs);

            // ✅ logits COPY (Dispose 이후에도 안전)
            string logitsName = _decoder.OutputMetadata.Keys.First(k => k == "logits" || k.EndsWith("logits", StringComparison.OrdinalIgnoreCase));
            var logits = CopyToDenseFloat(results.First(r => r.Name == logitsName).AsTensor<float>());

            // ✅ present도 반드시 COPY (이게 핵심)
            var present = new Dictionary<string, DenseTensor<float>>();
            foreach (var r in results)
            {
                if (!r.Name.StartsWith("present.", StringComparison.Ordinal)) continue;
                string pastName = r.Name.Replace("present.", "past_key_values.");
                present[pastName] = CopyToDenseFloat(r.AsTensor<float>());
            }

            if (present.Count == 0)
                throw new InvalidOperationException("Decoder outputs에 present.* 가 없습니다. decoder_model_merged.onnx export/merge를 확인하세요.");

            return (logits, present);
        }

        private Dictionary<string, DenseTensor<float>> CreateEmptyPastForDecoder(int pastLen)
        {
            var dict = new Dictionary<string, DenseTensor<float>>();

            foreach (var kv in _decoder.InputMetadata)
            {
                string name = kv.Key;
                if (!name.StartsWith("past_key_values.", StringComparison.Ordinal)) continue;

                var dims = kv.Value.Dimensions; // [-1,2,-1,64] 같은 형태
                if (dims.Length != 4) throw new InvalidOperationException($"Unexpected past rank for {name}: {dims.Length}");

                int b = (dims[0] > 0) ? dims[0] : 1;
                int h = (dims[1] > 0) ? dims[1] : 1;
                int p = pastLen;
                int d = (dims[3] > 0) ? dims[3] : 1;

                int total = checked(b * h * p * d);
                float[] data = (total == 0) ? Array.Empty<float>() : new float[total];

                dict[name] = new DenseTensor<float>(data, new[] { b, h, p, d });
            }

            if (dict.Count == 0)
                throw new InvalidOperationException("Decoder InputMetadata에서 past_key_values.* 를 찾지 못했습니다.");

            return dict;
        }

        // ------------------------------
        // Utils
        // ------------------------------

        private static DenseTensor<float> SoftwareBitmapToPixelValues(SoftwareBitmap bitmap, int targetW, int targetH)
        {
            if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
                bitmap = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);

            int srcW = bitmap.PixelWidth;
            int srcH = bitmap.PixelHeight;

            byte[] src = new byte[4 * srcW * srcH];
            bitmap.CopyToBuffer(src.AsBuffer());

            float[] dst = new float[1 * 3 * targetH * targetW];
            int plane = targetH * targetW;

            for (int y = 0; y < targetH; y++)
            {
                int sy = (int)((long)y * srcH / targetH);
                for (int x = 0; x < targetW; x++)
                {
                    int sx = (int)((long)x * srcW / targetW);
                    int srcIdx = (sy * srcW + sx) * 4;

                    float b = src[srcIdx + 0] / 255f;
                    float g = src[srcIdx + 1] / 255f;
                    float r = src[srcIdx + 2] / 255f;

                    // same as your WinML baseline
                    r = (r - 0.5f) / 0.5f;
                    g = (g - 0.5f) / 0.5f;
                    b = (b - 0.5f) / 0.5f;

                    int dstIdx = y * targetW + x;
                    dst[0 * plane + dstIdx] = r;
                    dst[1 * plane + dstIdx] = g;
                    dst[2 * plane + dstIdx] = b;
                }
            }

            return new DenseTensor<float>(dst, new[] { 1, 3, targetH, targetW });
        }

        private static long ArgMaxLastToken(DenseTensor<float> logits)
        {
            int seq = logits.Dimensions[1];
            int vocab = logits.Dimensions[2];
            int last = seq - 1;

            float bestVal = float.NegativeInfinity;
            int bestIdx = 0;
            for (int i = 0; i < vocab; i++)
            {
                float v = logits[0, last, i];
                if (v > bestVal)
                {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            return bestIdx;
        }

        // ✅ 핵심: ORT output tensor는 무조건 복사해서 DenseTensor로 만든다
        private static DenseTensor<float> CopyToDenseFloat(Tensor<float> t)
        {
            var dims = t.Dimensions.ToArray();     // int[]
            var data = t.ToArray();               // float[] (copy)
            return new DenseTensor<float>(data, dims);
        }

        private static string RequireInput(InferenceSession s, string name)
        {
            if (s.InputMetadata.ContainsKey(name)) return name;
            var hit = s.InputMetadata.Keys.FirstOrDefault(k => string.Equals(k, name, StringComparison.OrdinalIgnoreCase));
            if (hit != null) return hit;
            throw new InvalidOperationException($"Input '{name}' not found. Inputs: {string.Join(", ", s.InputMetadata.Keys)}");
        }

        private static void DumpOrtIO(InferenceSession s, string tag)
        {
            Console.WriteLine($"==== {tag} Inputs ====");
            foreach (var kv in s.InputMetadata)
                Console.WriteLine($"{kv.Key} : {kv.Value.ElementType} [{string.Join(",", kv.Value.Dimensions)}]");

            Console.WriteLine($"==== {tag} Outputs ====");
            foreach (var kv in s.OutputMetadata)
                Console.WriteLine($"{kv.Key} : {kv.Value.ElementType} [{string.Join(",", kv.Value.Dimensions)}]");
        }

        public void Dispose()
        {
            _vision?.Dispose();
            _embed?.Dispose();
            _decoder?.Dispose();
        }
    }
}
