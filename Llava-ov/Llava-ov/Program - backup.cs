// LearningModelSession 사용해 구현
//using Microsoft.AI.MachineLearning;
//using System;
//using System.Collections.Generic;
//using System.IO;
//using System.Linq;
//using System.Runtime.InteropServices.WindowsRuntime;
//using System.Threading.Tasks;

//using Windows.Graphics.Imaging;
//using Windows.Storage;
//using Windows.Storage.Streams;
//using Microsoft.ML.OnnxRuntime;

//namespace LlavaWinMLDemo
//{
//    internal class Program
//    {
//        static async Task Main(string[] args)
//        {
//            string baseDir = @"E:\Llava-onevision-onnx\final";
//            string visionPath = Path.Combine(baseDir, "vision_encoder.onnx");
//            string embedPath = Path.Combine(baseDir, "embed_tokens.onnx");
//            string decoderPath = Path.Combine(baseDir, "decoder_model_merged.onnx");

//            // 네가 Python으로 만든 prompt_caption_ids.txt (공백 구분 int64 ids)
//            long[] promptIds = LoadIdsFromTxt(Path.Combine(baseDir, "prompt_caption_ids.txt"));

//            var bitmap = await LoadImageAsync(@"E:\Llava-onevision-onnx\test\sample.jpg");

//            var engine = await LlavaOneVisionEngine.CreateAsync(visionPath, embedPath, decoderPath);

//            // Python에서 image_token_index 확인한 값
//            const long IMAGE_TOKEN_ID = 151646;

//            // eos_token_id는 tokenizer_config.json에서 확인해서 넣어야 정확함
//            // (너가 이전에 넣은 151645는 모델마다 다를 수 있어)
//            long eosTokenId = 151645; // TODO: tokenizer_config.json의 eos_token_id로 교체


//            string result = await engine.GenerateAsync(
//                bitmap,
//                promptIds,
//                imageTokenId: IMAGE_TOKEN_ID,
//                maxNewTokens: 64,
//                eosTokenId: eosTokenId
//            );

//            Console.WriteLine("=== OUTPUT ===");
//            Console.WriteLine(result);

//            engine.Dispose();
//            bitmap.Dispose();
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
//        private readonly LearningModelSession _visionSession;
//        private readonly LearningModelSession _embedSession;
//        private readonly LearningModelSession _decoderSession;

//        private LlavaOneVisionEngine(LearningModelSession vision, LearningModelSession embed, LearningModelSession decoder)
//        {
//            _visionSession = vision;
//            _embedSession = embed;
//            _decoderSession = decoder;
//        }

//        public static async Task<LlavaOneVisionEngine> CreateAsync(string visionPath, string embedPath, string decoderPath)
//        {
//            // GPU에서 DML 관련 DLL 문제(0x8007007E/0x80004005) 있었으니 일단 CPU 권장
//            var device = new LearningModelDevice(LearningModelDeviceKind.Cpu);

//            var visionModel = await LearningModel.LoadFromStorageFileAsync(await StorageFile.GetFileFromPathAsync(visionPath));
//            var embedModel = await LearningModel.LoadFromStorageFileAsync(await StorageFile.GetFileFromPathAsync(embedPath));
//            var decoderModel = await LearningModel.LoadFromStorageFileAsync(await StorageFile.GetFileFromPathAsync(decoderPath));

//            DumpModelIO(visionModel, "vision");
//            DumpModelIO(embedModel, "embed");
//            DumpModelIO(decoderModel, "decoder");

//            return new LlavaOneVisionEngine(
//                new LearningModelSession(visionModel, device),
//                new LearningModelSession(embedModel, device),
//                new LearningModelSession(decoderModel, device)
//            );
//        }

//        public async Task<string> GenerateAsync(
//            SoftwareBitmap bmp,
//            long[] promptIds,
//            long imageTokenId,
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            // 1) pixel_values
//            TensorFloat pixelValues = SoftwareBitmapToPixelValues(bmp, 384, 384);

//            // 2) image_features: [1, N, D]
//            TensorFloat imageFeatures = await RunVisionAsync(pixelValues);

//            // 3) text token embeddings: [1, S, D]
//            TensorFloat textEmbeds = await RunEmbedAsync(promptIds);

//            // 4) <image> 토큰(151646)을 image_features 시퀀스로 치환해서
//            //    decoder가 원하는 inputs_embeds / attention_mask / position_ids를 만든다.
//            var (mmEmbeds, attnMask, posIds) = BuildMultimodalInputs(
//                promptIds,
//                textEmbeds,
//                imageFeatures,
//                imageTokenId
//            );

//            // 5) decoder: inputs_embeds + (past kv)로 greedy decoding
//            List<long> gen = await GreedyDecodeWithPastAsync(
//                mmEmbeds,
//                attnMask,
//                posIds,
//                promptIds,      // 생성된 토큰을 ids로 추적하기 위해 넘김 (step>=1에서 embed 필요)
//                maxNewTokens,
//                eosTokenId
//            );

//            return $"[TOKENS] {string.Join(" ", gen)}";
//        }

//        // ------------------------------
//        // Vision / Embed
//        // ------------------------------

//        private async Task<TensorFloat> RunVisionAsync(TensorFloat pixelValues)
//        {
//            var binding = new LearningModelBinding(_visionSession);
//            binding.Bind("pixel_values", pixelValues);

//            var result = await _visionSession.EvaluateAsync(binding, "vision");
//            return (TensorFloat)result.Outputs["image_features"];
//        }

//        private async Task<TensorFloat> RunEmbedAsync(long[] inputIds)
//        {
//            var idsTensor = TensorInt64Bit.CreateFromArray(new long[] { 1, inputIds.Length }, inputIds);

//            var binding = new LearningModelBinding(_embedSession);
//            binding.Bind("input_ids", idsTensor);

//            var result = await _embedSession.EvaluateAsync(binding, "embed");
//            return (TensorFloat)result.Outputs["inputs_embeds"];
//        }

//        // ------------------------------
//        // Multimodal fusion:
//        // <image> token id 하나를 image_features (N개)로 "펼쳐서" inputs_embeds 구성
//        // ------------------------------

//        private static (TensorFloat inputsEmbeds, TensorInt64Bit attentionMask, TensorInt64Bit positionIds)
//            BuildMultimodalInputs(long[] promptIds, TensorFloat textEmbeds, TensorFloat imageFeatures, long imageTokenId)
//        {
//            // shapes
//            // textEmbeds: [1, S, D]
//            // imageFeatures: [1, N, D]
//            var tShape = textEmbeds.Shape;
//            var iShape = imageFeatures.Shape;

//            int S = (int)tShape[1];
//            int D = (int)tShape[2];
//            int N = (int)iShape[1];

//            // image token 위치 찾기 (보통 1개)
//            int imgPos = Array.IndexOf(promptIds, imageTokenId);
//            if (imgPos < 0)
//                throw new InvalidOperationException($"promptIds에 image_token_id({imageTokenId})가 없습니다. Python prompt 생성에서 <image>가 들어갔는지 확인하세요.");

//            // textEmbeds 값 읽기
//            var tVals = textEmbeds.GetAsVectorView();        // length: 1*S*D
//            var iVals = imageFeatures.GetAsVectorView();     // length: 1*N*D

//            // new sequence length: S - 1 + N
//            int newS = S - 1 + N;
//            float[] mm = new float[1 * newS * D];

//            // Helper: copy one token embedding (D floats)
//            void CopyTextToken(int srcTokenIdx, int dstTokenIdx)
//            {
//                int srcBase = srcTokenIdx * D;
//                int dstBase = dstTokenIdx * D;
//                for (int k = 0; k < D; k++)
//                    mm[dstBase + k] = tVals[srcBase + k];
//            }

//            void CopyImageToken(int srcImgIdx, int dstTokenIdx)
//            {
//                int srcBase = srcImgIdx * D;
//                int dstBase = dstTokenIdx * D;
//                for (int k = 0; k < D; k++)
//                    mm[dstBase + k] = iVals[srcBase + k];
//            }

//            // 1) before image token
//            int dst = 0;
//            for (int j = 0; j < imgPos; j++, dst++)
//                CopyTextToken(j, dst);

//            // 2) insert image features (N tokens)
//            for (int n = 0; n < N; n++, dst++)
//                CopyImageToken(n, dst);

//            // 3) after image token (skip the image token itself at imgPos)
//            for (int j = imgPos + 1; j < S; j++, dst++)
//                CopyTextToken(j, dst);

//            // attention_mask: 모두 1 (패딩 없다고 가정)
//            long[] am = Enumerable.Repeat(1L, newS).ToArray();
//            // position_ids: 0..newS-1
//            long[] pi = Enumerable.Range(0, newS).Select(x => (long)x).ToArray();

//            var mmEmbeds = TensorFloat.CreateFromArray(new long[] { 1, newS, D }, mm);
//            var attnMask = TensorInt64Bit.CreateFromArray(new long[] { 1, newS }, am);
//            var posIds = TensorInt64Bit.CreateFromArray(new long[] { 1, newS }, pi);

//            return (mmEmbeds, attnMask, posIds);
//        }

//        // ------------------------------
//        // Decoder (text-generation-with-past)
//        // decoder inputs (네 DumpModelIO 기준):
//        // attention_mask, position_ids, past_key_values.*, inputs_embeds
//        // outputs: logits, present.*.*
//        // ------------------------------

//        private async Task<List<long>> GreedyDecodeWithPastAsync(
//            TensorFloat initialInputsEmbeds,     // [1, S0, D]
//            TensorInt64Bit initialAttentionMask, // [1, S0]
//            TensorInt64Bit initialPositionIds,   // [1, S0]
//            long[] originalPromptIds,            // 생성 토큰을 embed할 때 사용
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            var generated = new List<long>();

//            // 0) step0: 전체 inputs_embeds로 1회 forward 해서 첫 토큰 뽑고 present kv 받기
//            var past = CreateEmptyPastLikeModelInputs();

//            var (logits0, present0) = await RunDecoderAsync(
//                initialInputsEmbeds,
//                initialAttentionMask,
//                initialPositionIds,
//                past
//            );

//            long nextId = ArgMaxLastToken(logits0);
//            generated.Add(nextId);
//            if (nextId == eosTokenId) return generated;

//            // 다음 step을 위한 past 세팅
//            past = present0;

//            // 1) 이후 step: 새로 생성된 토큰 1개만 inputs_embeds로 넣고, attention/position을 1개씩 증가
//            // attention_mask / position_ids는 "전체 길이" 기준으로 맞춰줘야 하므로
//            // 매 step마다 길이를 1씩 늘린 텐서를 새로 만든다(간단 버전).
//            int curLen = (int)initialAttentionMask.Shape[1];

//            // 현재까지의 attention mask를 리스트로 들고 있다가 1씩 append
//            var attnList = new List<long>(Enumerable.Repeat(1L, curLen));
//            long nextPos = curLen; // 다음 position id

//            for (int step = 1; step < maxNewTokens; step++)
//            {
//                // 새 토큰 1개 임베딩 얻기: embed_tokens 모델 사용
//                var oneEmbed = await RunEmbedAsync(new long[] { nextId }); // [1,1,D]

//                attnList.Add(1L);
//                curLen += 1;

//                var attnTensor = TensorInt64Bit.CreateFromArray(new long[] { 1, curLen }, attnList.ToArray());
//                var posTensor = TensorInt64Bit.CreateFromArray(new long[] { 1, 1 }, new long[] { nextPos });
//                nextPos += 1;

//                var (logits, present) = await RunDecoderAsync(
//                    oneEmbed,      // [1,1,D]
//                    attnTensor,    // [1, curLen]
//                    posTensor,     // [1,1]
//                    past
//                );

//                nextId = ArgMaxLastToken(logits);
//                generated.Add(nextId);

//                if (nextId == eosTokenId)
//                    break;

//                past = present;
//            }

//            return generated;
//        }

//        private async Task<(TensorFloat logits, Dictionary<string, object> present)>
//            RunDecoderAsync(
//                TensorFloat inputsEmbeds,
//                TensorInt64Bit attentionMask,
//                TensorInt64Bit positionIds,
//                Dictionary<string, object> pastKVs)
//        {
//            var binding = new LearningModelBinding(_decoderSession);

//            // ✅ DumpModelIO 기준 이름 그대로
//            binding.Bind("inputs_embeds", inputsEmbeds);
//            binding.Bind("attention_mask", attentionMask);
//            binding.Bind("position_ids", positionIds);

//            // past_key_values.* 바인딩
//            foreach (var kv in pastKVs)
//                binding.Bind(kv.Key, kv.Value);

//            var result = await _decoderSession.EvaluateAsync(binding, "decode");

//            var logits = (TensorFloat)result.Outputs["logits"];

//            // present.* 수집
//            var present = new Dictionary<string, object>();
//            foreach (var outKey in result.Outputs.Keys)
//            {
//                if (outKey.StartsWith("present."))
//                    present[outKey.Replace("present.", "past_key_values.")] = result.Outputs[outKey];
//            }

//            return (logits, present);
//        }

//        /// <summary>
//        /// decoder 입력에 맞는 "빈 past_key_values" 생성
//        /// - past_key_values.i.(key/value) 의 shape를 모델이 요구하는대로 맞춰야 함
//        /// - WinML에서는 TensorFeatureDescriptor.Shape에서 -1(dyn) 가 나올 수 있으니
//        ///   past_seq_len=0으로 초기화.
//        /// </summary>
//        private Dictionary<string, object> CreateEmptyPastLikeModelInputs()
//        {
//            // 모델 입력 feature에서 past_key_values 텐서들의 shape를 가져와서
//            // dyn(-1)은 0 또는 1로 대체. (여기서는 past_len=0)
//            var dict = new Dictionary<string, object>();

//            foreach (var f in _decoderSession.Model.InputFeatures)
//            {
//                if (!f.Name.StartsWith("past_key_values."))
//                    continue;

//                if (f is not TensorFeatureDescriptor tdesc)
//                    throw new InvalidOperationException($"Unexpected feature type for {f.Name}");

//                // Shape 예: [1, num_heads, past_len, head_dim] 같은 형태
//                // -1은 동적축. past_len은 0으로 시작.
//                long[] shape = tdesc.Shape.ToArray();

//                // 동적(-1)은 기본값을 넣어준다.
//                for (int i = 0; i < shape.Length; i++)
//                {
//                    if (shape[i] == -1)
//                    {
//                        // 관례: batch는 1, past_len은 0, 나머지는 1로 두면 안맞을 수 있음.
//                        // 제일 안전한건 "past_len 축"만 0이고 나머지는 1로 두는 것.
//                        // 대부분 past 텐서는 [1, H, P, D]라서
//                        // P축(3번째)이 -1인 경우가 많음.
//                        shape[i] = (i == 2) ? 0 : 1;
//                    }
//                }

//                // past tensor는 보통 float16/float32인데 WinML에선 TensorFloat로 받는 경우가 많음.
//                // 값은 0으로 초기화.
//                long total = 1;
//                foreach (var s in shape) total *= s;

//                float[] zeros = new float[total];
//                var t = TensorFloat.CreateFromArray(shape, zeros);

//                dict[f.Name] = t;
//            }

//            return dict;
//        }

//        // ------------------------------
//        // Utils
//        // ------------------------------

//        private static TensorFloat SoftwareBitmapToPixelValues(SoftwareBitmap bitmap, int targetW, int targetH)
//        {
//            if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
//            {
//                bitmap = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Ignore);
//            }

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

//                    r = (r - 0.5f) / 0.5f;
//                    g = (g - 0.5f) / 0.5f;
//                    b = (b - 0.5f) / 0.5f;

//                    int dstIdx = y * targetW + x;
//                    dst[0 * plane + dstIdx] = r;
//                    dst[1 * plane + dstIdx] = g;
//                    dst[2 * plane + dstIdx] = b;
//                }
//            }

//            return TensorFloat.CreateFromArray(new long[] { 1, 3, targetH, targetW }, dst);
//        }

//        private static long ArgMaxLastToken(TensorFloat logits)
//        {
//            // logits: [1, seq, vocab]
//            var shape = logits.Shape;
//            int seq = (int)shape[1];
//            int vocab = (int)shape[2];

//            var values = logits.GetAsVectorView();
//            int offset = (seq - 1) * vocab;

//            float bestVal = float.NegativeInfinity;
//            int bestIdx = 0;
//            for (int i = 0; i < vocab; i++)
//            {
//                float v = values[offset + i];
//                if (v > bestVal)
//                {
//                    bestVal = v;
//                    bestIdx = i;
//                }
//            }
//            return bestIdx;
//        }

//        public void Dispose()
//        {
//            _visionSession?.Dispose();
//            _embedSession?.Dispose();
//            _decoderSession?.Dispose();
//        }

//        static void DumpModelIO(LearningModel model, string tag)
//        {
//            Console.WriteLine($"==== {tag} Inputs ====");
//            foreach (var f in model.InputFeatures)
//                Console.WriteLine($"{f.Name} : {f.Kind}");

//            Console.WriteLine($"==== {tag} Outputs ====");
//            foreach (var f in model.OutputFeatures)
//                Console.WriteLine($"{f.Name} : {f.Kind}");
//        }
//    }
//}



/*using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Windows.AI.MachineLearning;
using Microsoft.Windows.ApplicationModel.DynamicDependency; // Bootstrap
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using Windows.Graphics.Imaging;
using Windows.Storage;
using Windows.Storage.Streams;
using System.Runtime.InteropServices.WindowsRuntime;

// InferenceSession으로 구현.
namespace LlavaWinMLDemo
{
    internal class Program
    {
        static async Task Main(string[] args)
        {
            // Windows App SDK DynamicDependency 초기화 (네가 쓰던 그대로)
            Bootstrap.Initialize(0x00010008);

            string baseDir = @"E:\Llava-onevision-onnx\Llava-ov\Llava-ov\final\";
            string visionPath = Path.Combine(baseDir, "vision_encoder.onnx");
            string embedPath = Path.Combine(baseDir, "embed_tokens.onnx");
            string decoderPath = Path.Combine(baseDir, "decoder_model_merged.onnx");

            long[] promptIds = LoadIdsFromTxt(Path.Combine(baseDir, "prompt_caption_ids.txt"));
            var bitmap = await LoadImageAsync(@"E:\Llava-onevision-onnx\test\sample.jpg");

            const long IMAGE_TOKEN_ID = 151646;
            long eosTokenId = 151645; // tokenizer_config.json의 eos_token_id로 교체 권장

            using var engine = await LlavaOneVisionEngine.CreateAsync(visionPath, embedPath, decoderPath);

            string result = await engine.GenerateAsync(
                bitmap,
                promptIds,
                imageTokenId: IMAGE_TOKEN_ID,
                maxNewTokens: 64,
                eosTokenId: eosTokenId
            );

            Console.WriteLine("=== OUTPUT ===");
            Console.WriteLine(result);

            bitmap.Dispose();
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
            // (1) ORT Env (1회만 만들면 되는데 샘플 수준에서는 그냥 호출)
            EnvironmentCreationOptions envOptions = new()
            {
                logId = "LlavaOneVision",
                logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
            };
            _ = OrtEnv.CreateInstanceWithOptions(ref envOptions);

            // (2) Windows ML EP 설치/등록(“강제 사용”X, 기반만 준비)
            //     - 여기서 COMException 났던 건 Bootstrap.Initialize 없어서였음 (지금은 포함)
            var catalog = ExecutionProviderCatalog.GetDefault();
            await catalog.EnsureAndRegisterCertifiedAsync();

            // (3) SessionOptions
            // ✅ 주의: EP Selection Policy를 켜면 OpenVINO 같은 EP가 decoder에 붙을 수 있고,
            //         OpenVINO가 0-length past 텐서 등에 민감해서 런타임 이슈가 생길 수 있음.
            //         가장 안정적인 방법: vision/embed는 policy로 두고, decoder만 CPU EP로 고정.
            var soVision = new SessionOptions();
            soVision.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

            var soEmbed = new SessionOptions();
            soEmbed.SetEpSelectionPolicy(ExecutionProviderDevicePolicy.PREFER_GPU);

            var soDecoder = new SessionOptions();
            // decoder는 일단 “안정성 우선”으로 CPU EP 고정 (OpenVINO로 안 가게)
            // (원하면 나중에 decoder만 다른 EP로 튜닝)
            soDecoder.AppendExecutionProvider_CPU(0);

            var vision = new InferenceSession(visionPath, soVision);
            var embed = new InferenceSession(embedPath, soEmbed);
            var decoder = new InferenceSession(decoderPath, soDecoder);

            DumpOrtIO(vision, "vision");
            DumpOrtIO(embed, "embed");
            DumpOrtIO(decoder, "decoder");

            return new LlavaOneVisionEngine(vision, embed, decoder);
        }

        public async Task<string> GenerateAsync(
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
                promptIds,
                textEmbeds,
                imageFeatures,
                imageTokenId
            );

            List<long> gen = await GreedyDecodeWithPastAsync(
                mmEmbeds,
                attnMask,
                posIds,
                maxNewTokens,
                eosTokenId
            );

            return $"[TOKENS] {string.Join(" ", gen)}";
        }

        // ------------------------------
        // Vision / Embed (ORT)
        // ------------------------------

        private DenseTensor<float> RunVision(DenseTensor<float> pixelValues)
        {
            string inputName = _vision.InputMetadata.Keys.First(); // pixel_values
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(inputName, pixelValues)
            };

            using var results = _vision.Run(inputs);
            string outName = _vision.OutputMetadata.Keys.First(); // image_features
            return AsDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
        }

        private DenseTensor<float> RunEmbed(long[] inputIds)
        {
            string inputName = _embed.InputMetadata.Keys.First(); // input_ids
            var idsTensor = new DenseTensor<long>(new[] { 1, inputIds.Length });
            for (int i = 0; i < inputIds.Length; i++) idsTensor[0, i] = inputIds[i];

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(inputName, idsTensor)
            };

            using var results = _embed.Run(inputs);
            string outName = _embed.OutputMetadata.Keys.First(); // inputs_embeds
            return AsDenseFloat(results.First(r => r.Name == outName).AsTensor<float>());
        }

        // ------------------------------
        // Multimodal fusion
        // ------------------------------

        private static (DenseTensor<float> inputsEmbeds, DenseTensor<long> attentionMask, DenseTensor<long> positionIds)
            BuildMultimodalInputs(long[] promptIds, DenseTensor<float> textEmbeds, DenseTensor<float> imageFeatures, long imageTokenId)
        {
            int S = textEmbeds.Dimensions[1];
            int D = textEmbeds.Dimensions[2];
            int N = imageFeatures.Dimensions[1];

            int imgPos = Array.IndexOf(promptIds, imageTokenId);
            if (imgPos < 0)
                throw new InvalidOperationException($"promptIds에 image_token_id({imageTokenId})가 없습니다. <image> 포함 여부를 확인하세요.");

            int newS = S - 1 + N;
            var mm = new DenseTensor<float>(new[] { 1, newS, D });

            void CopyText(int src, int dst)
            {
                for (int k = 0; k < D; k++) mm[0, dst, k] = textEmbeds[0, src, k];
            }
            void CopyImg(int src, int dst)
            {
                for (int k = 0; k < D; k++) mm[0, dst, k] = imageFeatures[0, src, k];
            }

            int d = 0;
            for (int j = 0; j < imgPos; j++, d++) CopyText(j, d);
            for (int n = 0; n < N; n++, d++) CopyImg(n, d);
            for (int j = imgPos + 1; j < S; j++, d++) CopyText(j, d);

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
        // Decoder (ORT): greedy with past
        // ------------------------------

        private async Task<List<long>> GreedyDecodeWithPastAsync(
            DenseTensor<float> initialInputsEmbeds,
            DenseTensor<long> initialAttentionMask,
            DenseTensor<long> initialPositionIds,
            int maxNewTokens,
            long eosTokenId)
        {
            var generated = new List<long>();

            // ✅ 반드시 “빈 past 텐서”를 실제로 만들어서 넣는다
            var past = CreateEmptyPastForDecoder(pastLen: 0);

            // step0: full prompt
            var (logits0, present0) = RunDecoder(
                initialInputsEmbeds,
                initialAttentionMask,
                initialPositionIds,
                past
            );

            long nextId = ArgMaxLastToken(logits0);
            generated.Add(nextId);
            if (nextId == eosTokenId) return generated;

            past = present0;

            int curLen = initialAttentionMask.Dimensions[1];
            var attnList = new List<long>(Enumerable.Repeat(1L, curLen));
            long nextPos = curLen;

            for (int step = 1; step < maxNewTokens; step++)
            {
                var oneEmbed = RunEmbed(new long[] { nextId }); // [1,1,D]

                attnList.Add(1);
                curLen += 1;

                var attnTensor = new DenseTensor<long>(new[] { 1, curLen });
                for (int i = 0; i < curLen; i++) attnTensor[0, i] = attnList[i];

                var posTensor = new DenseTensor<long>(new[] { 1, 1 });
                posTensor[0, 0] = nextPos;
                nextPos++;

                var (logits, present) = RunDecoder(
                    oneEmbed,
                    attnTensor,
                    posTensor,
                    past
                );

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
            var inputs = new List<NamedOnnxValue>();

            string nameInputsEmbeds = RequireInput(_decoder, "inputs_embeds");
            string nameAttn = RequireInput(_decoder, "attention_mask");
            string namePos = RequireInput(_decoder, "position_ids");

            inputs.Add(NamedOnnxValue.CreateFromTensor(nameInputsEmbeds, inputsEmbeds));
            inputs.Add(NamedOnnxValue.CreateFromTensor(nameAttn, attentionMask));
            inputs.Add(NamedOnnxValue.CreateFromTensor(namePos, positionIds));

            // ✅ past_key_values.* 를 “전부” 넣는다 (constructed tensor 보장)
            foreach (var kv in pastKVs)
            {
                inputs.Add(NamedOnnxValue.CreateFromTensor(kv.Key, kv.Value));
            }

            using var results = _decoder.Run(inputs);

            string logitsName =
                _decoder.OutputMetadata.Keys.First(k => k == "logits" || k.EndsWith("logits", StringComparison.OrdinalIgnoreCase));
            var logits = AsDenseFloat(results.First(r => r.Name == logitsName).AsTensor<float>());

            // ✅ present.* 를 다음 step past_key_values.* 로 변환해서 저장
            var present = new Dictionary<string, DenseTensor<float>>();
            foreach (var r in results)
            {
                if (!r.Name.StartsWith("present.", StringComparison.Ordinal)) continue;

                string pastName = r.Name.Replace("present.", "past_key_values.");
                present[pastName] = AsDenseFloat(r.AsTensor<float>());
            }

            // 모델이 present를 안 내보내면(변환 모델 문제) 여기서 바로 알 수 있게 방어
            if (present.Count == 0)
                throw new InvalidOperationException("Decoder outputs에 present.* 가 없습니다. decoder_model_merged.onnx export/merge 구성을 확인하세요.");

            return (logits, present);
        }

        /// <summary>
        /// decoder의 past_key_values.* 입력 메타를 참고해서 “실제 DenseTensor<float>”를 생성한다.
        /// past shape 예: [-1,2,-1,64] -> [1,2,pastLen,64]
        /// </summary>
        private Dictionary<string, DenseTensor<float>> CreateEmptyPastForDecoder(int pastLen)
        {
            var dict = new Dictionary<string, DenseTensor<float>>();

            foreach (var kv in _decoder.InputMetadata)
            {
                var name = kv.Key;
                if (!name.StartsWith("past_key_values.", StringComparison.Ordinal)) continue;

                var dims = kv.Value.Dimensions; // int[] (동적축은 -1)
                if (dims.Length != 4)
                    throw new InvalidOperationException($"Unexpected past kv rank for {name}: {dims.Length}");

                int b = (dims[0] > 0) ? dims[0] : 1;
                int h = (dims[1] > 0) ? dims[1] : 1;       // 네 모델은 2
                int p = pastLen;                           // 동적 past_len 축
                int d = (dims[3] > 0) ? dims[3] : 1;       // 네 모델은 64

                // 데이터 크기 = b*h*p*d. p=0이면 Array.Empty<float>() 사용 가능
                int total = checked(b * h * p * d);
                float[] data = (total == 0) ? Array.Empty<float>() : new float[total];

                dict[name] = new DenseTensor<float>(data, new[] { b, h, p, d });
            }

            if (dict.Count == 0)
                throw new InvalidOperationException("Decoder InputMetadata에서 past_key_values.* 입력을 찾지 못했습니다.");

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

        private static DenseTensor<float> AsDenseFloat(Tensor<float> t)
        {
            return (t as DenseTensor<float>) ?? new DenseTensor<float>(t.ToArray(), t.Dimensions.ToArray());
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
*/