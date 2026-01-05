//using Microsoft.ML.OnnxRuntime;
//using Microsoft.ML.OnnxRuntime.Tensors;
//using Microsoft.Windows.AI.MachineLearning;
//using Microsoft.Windows.ApplicationModel.DynamicDependency; // Bootstrap
//using System;
//using System.Collections.Generic;
//using System.IO;
//using System.Linq;
//using System.Threading.Tasks;
//using Tokenizers.HuggingFace.Tokenizer;
//using Windows.Graphics.Imaging;
//using Windows.Storage;
//using Windows.Storage.Streams;
//using System.Runtime.InteropServices.WindowsRuntime;

//namespace LlavaWinMLDemo
//{
//    internal class Program
//    {
//        static async Task Main(string[] args)
//        {
//            // ✅ Windows App SDK DynamicDependency 초기화 (필수)
//            Bootstrap.Initialize(0x00010008);

//            string baseDir = @"E:\Llava-onevision-onnx\Llava-ov\Llava-ov\final\";
//            string visionPath = Path.Combine(baseDir, "vision_encoder.onnx");
//            string embedPath = Path.Combine(baseDir, "embed_tokens.onnx");
//            string decoderPath = Path.Combine(baseDir, "decoder_model_merged.onnx");

//            // ✅ tokenizer.json
//            string tokenizerPath = Path.Combine(baseDir, "tokenizer.json");

//            // ✅ prompt ids (python에서 생성)
//            long[] promptIds = LoadIdsFromTxt(Path.Combine(baseDir, "prompt_caption_ids.txt"));

//            var bitmap = await LoadImageAsync(@"E:\Llava-onevision-onnx\test\sample.jpg");

//            // ✅ tokenizer 로드
//            var tokenizer = Tokenizer.FromFile(tokenizerPath);

//            // LLaVA OneVision special ids (너가 이미 확인한 값 기준)
//            const long IMAGE_TOKEN_ID = 151646;
//            long eosTokenId = 151645; // tokenizer_config.json의 eos_token_id로 교체 권장(정확히)
//            long padTokenId = 151643; // tokenizer_config.json의 pad_token_id로 교체 권장(정확히)

//            using var engine = await LlavaOneVisionEngine.CreateAsync(visionPath, embedPath, decoderPath);

//            // ✅ 토큰 ID 생성
//            List<long> genIds = await engine.GenerateTokenIdsAsync(
//                bitmap,
//                promptIds,
//                imageTokenId: IMAGE_TOKEN_ID,
//                maxNewTokens: 128,
//                eosTokenId: eosTokenId
//            );

//            // ✅ eos/pad 이후 제거
//            genIds = TrimAfterEosPad(genIds, eosTokenId, padTokenId);

//            // ✅ tokenizer로 자연어 디코딩 (uint 기반이 안전)
//            string text = tokenizer.Decode(
//                genIds.Select(x => (uint)x),
//                skipSpecialTokens: true
//            );

//            Console.WriteLine("=== OUTPUT TEXT ===");
//            Console.WriteLine(text);

//            bitmap.Dispose();
//        }

//        static List<long> TrimAfterEosPad(List<long> ids, long eos, long pad)
//        {
//            int cut = ids.Count;
//            for (int i = 0; i < ids.Count; i++)
//            {
//                if (ids[i] == eos || ids[i] == pad)
//                {
//                    cut = i;
//                    break;
//                }
//            }
//            return ids.Take(cut).ToList();
//        }

//        static long[] LoadIdsFromTxt(string path)
//        {
//            var parts = File.ReadAllText(path)
//                .Split(new[] { ' ', '\t', '\r', '\n', ',' }, StringSplitOptions.RemoveEmptyEntries);
//            return parts.Select(long.Parse).ToArray();
//        }

//        static async Task<SoftwareBitmap> LoadImageAsync(string absolutePath)
//        {
//            StorageFile file = await StorageFile.GetFileFromPathAsync(absolutePath);
//            using IRandomAccessStream stream = await file.OpenAsync(FileAccessMode.Read);

//            BitmapDecoder decoder = await BitmapDecoder.CreateAsync(stream);
//            SoftwareBitmap sb = await decoder.GetSoftwareBitmapAsync(BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);

//            if (sb.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
//            {
//                var converted = SoftwareBitmap.Convert(sb, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);
//                sb.Dispose();
//                sb = converted;
//            }
//            return sb;
//        }
//    }

//    public sealed class LlavaOneVisionEngine : IDisposable
//    {
//        private readonly InferenceSession _vision;
//        private readonly InferenceSession _embed;
//        private readonly InferenceSession _decoder;

//        private LlavaOneVisionEngine(InferenceSession vision, InferenceSession embed, InferenceSession decoder)
//        {
//            _vision = vision;
//            _embed = embed;
//            _decoder = decoder;
//        }

//        public static async Task<LlavaOneVisionEngine> CreateAsync(string visionPath, string embedPath, string decoderPath)
//        {
//            // (1) ORT Env
//            EnvironmentCreationOptions envOptions = new()
//            {
//                logId = "LlavaOneVision",
//                logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
//            };
//            _ = OrtEnv.CreateInstanceWithOptions(ref envOptions);

//            // (2) 최신 WindowsML EP 설치/등록 (필수)
//            var catalog = ExecutionProviderCatalog.GetDefault();
//            await catalog.EnsureAndRegisterCertifiedAsync();

//            // (3) SessionOptions 구성
//            // vision/embed: GPU 선호 (원하면 PREFER_CPU로 변경)
//            var soVision = new SessionOptions();
//            soVision.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

//            var soEmbed = new SessionOptions();
//            soEmbed.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

//            // decoder: 안정성 우선(EP 선택 정책 OFF) + CPU EP 고정
//            // (OpenVINO / 기타 EP가 past_len=0에 민감해서 런타임 이슈 나는 경우 회피)
//            var soDecoder = new SessionOptions();
//            soDecoder.AppendExecutionProvider_CPU(0);

//            var vision = new InferenceSession(visionPath, soVision);
//            var embed = new InferenceSession(embedPath, soEmbed);
//            var decoder = new InferenceSession(decoderPath, soDecoder);

//            DumpOrtIO(vision, "vision");
//            DumpOrtIO(embed, "embed");
//            DumpOrtIO(decoder, "decoder");

//            return new LlavaOneVisionEngine(vision, embed, decoder);
//        }

//        // ✅ WinML working 코드와 동일: "토큰 ID 리스트" 리턴
//        public async Task<List<long>> GenerateTokenIdsAsync(
//            SoftwareBitmap bmp,
//            long[] promptIds,
//            long imageTokenId,
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            // 1) pixel_values
//            DenseTensor<float> pixelValues = SoftwareBitmapToPixelValues(bmp, 384, 384);

//            // 2) image_features: [1,729,896]
//            DenseTensor<float> imageFeatures = RunVision(pixelValues);

//            // 3) text token embeddings: [1,S,896]
//            DenseTensor<float> textEmbeds = RunEmbed(promptIds);

//            // 4) multimodal fusion
//            var (mmEmbeds, attnMask, posIds) = BuildMultimodalInputs(
//                promptIds, textEmbeds, imageFeatures, imageTokenId
//            );

//            // 5) decoder greedy decode with past
//            List<long> gen = await GreedyDecodeWithPastAsync(
//                mmEmbeds, attnMask, posIds,
//                maxNewTokens, eosTokenId
//            );

//            return gen;
//        }

//        // ------------------------------
//        // Vision / Embed (ORT)
//        // ------------------------------

//        private DenseTensor<float> RunVision(DenseTensor<float> pixelValues)
//        {
//            string inputName = _vision.InputMetadata.Keys.First(); // pixel_values
//            var inputs = new List<NamedOnnxValue>
//            {
//                NamedOnnxValue.CreateFromTensor(inputName, pixelValues)
//            };

//            using var results = _vision.Run(inputs);
//            string outName = _vision.OutputMetadata.Keys.First(); // image_features
//            return AsDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
//        }

//        private DenseTensor<float> RunEmbed(long[] inputIds)
//        {
//            string inputName = _embed.InputMetadata.Keys.First(); // input_ids
//            var idsTensor = new DenseTensor<long>(new[] { 1, inputIds.Length });
//            for (int i = 0; i < inputIds.Length; i++) idsTensor[0, i] = inputIds[i];

//            var inputs = new List<NamedOnnxValue>
//            {
//                NamedOnnxValue.CreateFromTensor(inputName, idsTensor)
//            };

//            using var results = _embed.Run(inputs);
//            string outName = _embed.OutputMetadata.Keys.First(); // inputs_embeds
//            return AsDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
//        }

//        // ------------------------------
//        // Multimodal fusion (WinML 코드와 동일 의미)
//        // ------------------------------

//        private static (DenseTensor<float> inputsEmbeds, DenseTensor<long> attentionMask, DenseTensor<long> positionIds)
//            BuildMultimodalInputs(long[] promptIds, DenseTensor<float> textEmbeds, DenseTensor<float> imageFeatures, long imageTokenId)
//        {
//            int S = textEmbeds.Dimensions[1];
//            int D = textEmbeds.Dimensions[2];
//            int N = imageFeatures.Dimensions[1];

//            int imgPos = Array.IndexOf(promptIds, imageTokenId);
//            if (imgPos < 0)
//                throw new InvalidOperationException($"promptIds에 image_token_id({imageTokenId})가 없습니다.");

//            int newS = S - 1 + N;
//            var mm = new DenseTensor<float>(new[] { 1, newS, D });

//            void CopyText(int src, int dst)
//            {
//                for (int k = 0; k < D; k++) mm[0, dst, k] = textEmbeds[0, src, k];
//            }
//            void CopyImg(int src, int dst)
//            {
//                for (int k = 0; k < D; k++) mm[0, dst, k] = imageFeatures[0, src, k];
//            }

//            int d = 0;
//            for (int j = 0; j < imgPos; j++, d++) CopyText(j, d);
//            for (int n = 0; n < N; n++, d++) CopyImg(n, d);
//            for (int j = imgPos + 1; j < S; j++, d++) CopyText(j, d);

//            var attn = new DenseTensor<long>(new[] { 1, newS });
//            var pos = new DenseTensor<long>(new[] { 1, newS });
//            for (int i = 0; i < newS; i++)
//            {
//                attn[0, i] = 1;
//                pos[0, i] = i;
//            }

//            return (mm, attn, pos);
//        }

//        // ------------------------------
//        // Decoder (ORT): greedy with past
//        // ------------------------------

//        private async Task<List<long>> GreedyDecodeWithPastAsync(
//            DenseTensor<float> initialInputsEmbeds,
//            DenseTensor<long> initialAttentionMask,
//            DenseTensor<long> initialPositionIds,
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            var generated = new List<long>();

//            // ✅ “constructed tensor”로 past를 만들어서 반드시 전부 넣기
//            var past = CreateEmptyPastForDecoder(pastLen: 0);

//            // step0: full prompt forward
//            var (logits0, present0) = RunDecoder(
//                initialInputsEmbeds,
//                initialAttentionMask,
//                initialPositionIds,
//                past
//            );

//            long nextId = ArgMaxLastToken(logits0);
//            generated.Add(nextId);
//            if (nextId == eosTokenId) return generated;

//            past = present0;

//            int curLen = initialAttentionMask.Dimensions[1];
//            var attnList = new List<long>(Enumerable.Repeat(1L, curLen));
//            long nextPos = curLen;

//            for (int step = 1; step < maxNewTokens; step++)
//            {
//                // 새 토큰 1개 임베딩
//                var oneEmbed = RunEmbed(new long[] { nextId }); // [1,1,D]

//                attnList.Add(1);
//                curLen += 1;

//                var attnTensor = new DenseTensor<long>(new[] { 1, curLen });
//                for (int i = 0; i < curLen; i++) attnTensor[0, i] = attnList[i];

//                var posTensor = new DenseTensor<long>(new[] { 1, 1 });
//                posTensor[0, 0] = nextPos;
//                nextPos++;

//                var (logits, present) = RunDecoder(
//                    oneEmbed,
//                    attnTensor,
//                    posTensor,
//                    past
//                );

//                nextId = ArgMaxLastToken(logits);
//                generated.Add(nextId);

//                if (nextId == eosTokenId) break;
//                past = present;
//            }

//            await Task.CompletedTask;
//            return generated;
//        }

//        private (DenseTensor<float> logits, Dictionary<string, DenseTensor<float>> present) RunDecoder(
//            DenseTensor<float> inputsEmbeds,
//            DenseTensor<long> attentionMask,
//            DenseTensor<long> positionIds,
//            Dictionary<string, DenseTensor<float>> pastKVs)
//        {
//            var inputs = new List<NamedOnnxValue>();

//            string nameInputsEmbeds = RequireInput(_decoder, "inputs_embeds");
//            string nameAttn = RequireInput(_decoder, "attention_mask");
//            string namePos = RequireInput(_decoder, "position_ids");

//            inputs.Add(NamedOnnxValue.CreateFromTensor(nameInputsEmbeds, inputsEmbeds));
//            inputs.Add(NamedOnnxValue.CreateFromTensor(nameAttn, attentionMask));
//            inputs.Add(NamedOnnxValue.CreateFromTensor(namePos, positionIds));

//            // ✅ past_key_values.* 를 “모두” constructed DenseTensor로 넣는다
//            foreach (var kv in pastKVs)
//            {
//                inputs.Add(NamedOnnxValue.CreateFromTensor(kv.Key, kv.Value));
//            }

//            using var results = _decoder.Run(inputs);

//            // logits
//            string logitsName =
//                _decoder.OutputMetadata.Keys.First(k => k == "logits" || k.EndsWith("logits", StringComparison.OrdinalIgnoreCase));
//            var logits = AsDenseFloat(results.First(r => r.Name == logitsName).AsTensor<float>());

//            // present.*
//            var present = new Dictionary<string, DenseTensor<float>>();
//            foreach (var r in results)
//            {
//                if (!r.Name.StartsWith("present.", StringComparison.Ordinal)) continue;
//                string pastName = r.Name.Replace("present.", "past_key_values.");
//                present[pastName] = AsDenseFloat(r.AsTensor<float>());
//            }

//            if (present.Count == 0)
//                throw new InvalidOperationException("Decoder outputs에 present.* 가 없습니다. decoder_model_merged.onnx export/merge 구성을 확인하세요.");

//            return (logits, present);
//        }

//        /// <summary>
//        /// decoder past_key_values.* 입력 메타 기반으로 “실제 DenseTensor<float>” 생성
//        /// past shape 예: [-1,2,-1,64] -> [1,2,pastLen,64]
//        /// </summary>
//        private Dictionary<string, DenseTensor<float>> CreateEmptyPastForDecoder(int pastLen)
//        {
//            var dict = new Dictionary<string, DenseTensor<float>>();

//            foreach (var kv in _decoder.InputMetadata)
//            {
//                var name = kv.Key;
//                if (!name.StartsWith("past_key_values.", StringComparison.Ordinal)) continue;

//                var dims = kv.Value.Dimensions; // 동적축은 -1
//                if (dims.Length != 4)
//                    throw new InvalidOperationException($"Unexpected past kv rank for {name}: {dims.Length}");

//                int b = (dims[0] > 0) ? dims[0] : 1;
//                int h = (dims[1] > 0) ? dims[1] : 1; // 네 모델은 2
//                int p = pastLen;                     // past_len
//                int d = (dims[3] > 0) ? dims[3] : 1; // 네 모델은 64

//                int total = checked(b * h * p * d);
//                float[] data = (total == 0) ? Array.Empty<float>() : new float[total];

//                dict[name] = new DenseTensor<float>(data, new[] { b, h, p, d });
//            }

//            if (dict.Count == 0)
//                throw new InvalidOperationException("Decoder InputMetadata에서 past_key_values.* 입력을 찾지 못했습니다.");

//            return dict;
//        }

//        // ------------------------------
//        // Utils
//        // ------------------------------

//        private static DenseTensor<float> SoftwareBitmapToPixelValues(SoftwareBitmap bitmap, int targetW, int targetH)
//        {
//            if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
//                bitmap = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);

//            int srcW = bitmap.PixelWidth;
//            int srcH = bitmap.PixelHeight;

//            byte[] src = new byte[4 * srcW * srcH];
//            bitmap.CopyToBuffer(src.AsBuffer());

//            float[] dst = new float[1 * 3 * targetH * targetW];
//            int plane = targetH * targetW;

//            for (int y = 0; y < targetH; y++)
//            {
//                int sy = (int)((long)y * srcH / targetH);
//                for (int x = 0; x < targetW; x++)
//                {
//                    int sx = (int)((long)x * srcW / targetW);
//                    int srcIdx = (sy * srcW + sx) * 4;

//                    float b = src[srcIdx + 0] / 255f;
//                    float g = src[srcIdx + 1] / 255f;
//                    float r = src[srcIdx + 2] / 255f;

//                    // (x - 0.5)/0.5
//                    r = (r - 0.5f) / 0.5f;
//                    g = (g - 0.5f) / 0.5f;
//                    b = (b - 0.5f) / 0.5f;

//                    int dstIdx = y * targetW + x;
//                    dst[0 * plane + dstIdx] = r;
//                    dst[1 * plane + dstIdx] = g;
//                    dst[2 * plane + dstIdx] = b;
//                }
//            }

//            return new DenseTensor<float>(dst, new[] { 1, 3, targetH, targetW });
//        }

//        private static long ArgMaxLastToken(DenseTensor<float> logits)
//        {
//            int seq = logits.Dimensions[1];
//            int vocab = logits.Dimensions[2];
//            int last = seq - 1;

//            float bestVal = float.NegativeInfinity;
//            int bestIdx = 0;
//            for (int i = 0; i < vocab; i++)
//            {
//                float v = logits[0, last, i];
//                if (v > bestVal)
//                {
//                    bestVal = v;
//                    bestIdx = i;
//                }
//            }
//            return bestIdx;
//        }

//        private static DenseTensor<float> AsDenseFloat(Tensor<float> t)
//        {
//            return (t as DenseTensor<float>) ?? new DenseTensor<float>(t.ToArray(), t.Dimensions.ToArray());
//        }

//        private static string RequireInput(InferenceSession s, string name)
//        {
//            if (s.InputMetadata.ContainsKey(name)) return name;
//            var hit = s.InputMetadata.Keys.FirstOrDefault(k => string.Equals(k, name, StringComparison.OrdinalIgnoreCase));
//            if (hit != null) return hit;
//            throw new InvalidOperationException($"Input '{name}' not found. Inputs: {string.Join(", ", s.InputMetadata.Keys)}");
//        }

//        private static void DumpOrtIO(InferenceSession s, string tag)
//        {
//            Console.WriteLine($"==== {tag} Inputs ====");
//            foreach (var kv in s.InputMetadata)
//                Console.WriteLine($"{kv.Key} : {kv.Value.ElementType} [{string.Join(",", kv.Value.Dimensions)}]");

//            Console.WriteLine($"==== {tag} Outputs ====");
//            foreach (var kv in s.OutputMetadata)
//                Console.WriteLine($"{kv.Key} : {kv.Value.ElementType} [{string.Join(",", kv.Value.Dimensions)}]");
//        }

//        public void Dispose()
//        {
//            _vision?.Dispose();
//            _embed?.Dispose();
//            _decoder?.Dispose();
//        }
//    }
//}
