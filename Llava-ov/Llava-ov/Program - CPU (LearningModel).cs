//using Microsoft.AI.MachineLearning;
//using System;
//using System.Collections.Generic;
//using System.IO;
//using System.Linq;
//using System.Runtime.InteropServices.WindowsRuntime;
//using System.Threading.Tasks;
//using Tokenizers.HuggingFace.Tokenizer;
//using Windows.Graphics.Imaging;
//using Windows.Storage;
//using Windows.Storage.Streams;

//namespace LlavaWinMLDemo
//{
//    internal class Program
//    {
//        static async Task Main(string[] args)
//        {
//            string baseDir = @"E:\Llava-onevision-onnx\Llava-ov\Llava-ov\final\";
//            string visionPath = Path.Combine(baseDir, "vision_encoder.onnx");
//            string embedPath = Path.Combine(baseDir, "embed_tokens.onnx");
//            string decoderPath = Path.Combine(baseDir, "decoder_model_merged.onnx");

//            // ✅ tokenizer.json 경로
//            string tokenizerPath = Path.Combine(baseDir, "tokenizer.json");

//            // prompt ids (python에서 생성)
//            long[] promptIds = LoadIdsFromTxt(Path.Combine(baseDir, "prompt_caption_ids.txt"));

//            var bitmap = await LoadImageAsync(@"E:\Llava-onevision-onnx\test\sample.jpg");

//            // ✅ tokenizer 로드
//            var tokenizer = Tokenizer.FromFile(tokenizerPath);

//            var engine = await LlavaOneVisionEngine.CreateAsync(visionPath, embedPath, decoderPath);

//            const long IMAGE_TOKEN_ID = 151646;
//            long eosTokenId = 151645;
//            long padTokenId = 151643;

//            // ✅ "토큰 리스트"를 먼저 받고
//            List<long> genIds = await engine.GenerateTokenIdsAsync(
//                bitmap,
//                promptIds,
//                imageTokenId: IMAGE_TOKEN_ID,
//                maxNewTokens: 128,
//                eosTokenId: eosTokenId
//            );

//            // ✅ eos/pad 이후 제거(안전)
//            genIds = TrimAfterEosPad(genIds, eosTokenId, padTokenId);

//            // ✅ tokenizer로 자연어 디코딩
//            // HuggingFace.Tokenizers는 int[] 기반이 안전해서 변환
//            string text = tokenizer.Decode(
//                genIds.Select(x => (uint)x),   // long -> uint
//                skipSpecialTokens: true
//            );

//            Console.WriteLine("=== OUTPUT TEXT ===");
//            Console.WriteLine(text);

//            engine.Dispose();
//            bitmap.Dispose();
//        }

//        static List<long> TrimAfterEosPad(List<long> ids, long eos, long pad)
//        {
//            int cut = ids.Count;
//            for (int i = 0; i < ids.Count; i++)
//            {
//                if (ids[i] == eos || ids[i] == pad)
//                {
//                    cut = i; // eos/pad 직전까지만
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


//        // ✅ 기존 GenerateAsync 대신: "토큰 ID 리스트"를 리턴하는 함수
//        public async Task<List<long>> GenerateTokenIdsAsync(
//            SoftwareBitmap bmp,
//            long[] promptIds,
//            long imageTokenId,
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            TensorFloat pixelValues = SoftwareBitmapToPixelValues(bmp, 384, 384);

//            TensorFloat imageFeatures = await RunVisionAsync(pixelValues);
//            TensorFloat textEmbeds = await RunEmbedAsync(promptIds);

//            var (mmEmbeds, attnMask, posIds) = BuildMultimodalInputs(
//                promptIds, textEmbeds, imageFeatures, imageTokenId
//            );

//            List<long> gen = await GreedyDecodeWithPastAsync(
//                mmEmbeds, attnMask, posIds,
//                maxNewTokens, eosTokenId
//            );

//            return gen;
//        }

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

//        private static (TensorFloat inputsEmbeds, TensorInt64Bit attentionMask, TensorInt64Bit positionIds)
//            BuildMultimodalInputs(long[] promptIds, TensorFloat textEmbeds, TensorFloat imageFeatures, long imageTokenId)
//        {
//            var tShape = textEmbeds.Shape;
//            var iShape = imageFeatures.Shape;

//            int S = (int)tShape[1];
//            int D = (int)tShape[2];
//            int N = (int)iShape[1];

//            int imgPos = Array.IndexOf(promptIds, imageTokenId);
//            if (imgPos < 0)
//                throw new InvalidOperationException($"promptIds에 image_token_id({imageTokenId})가 없습니다.");

//            var tVals = textEmbeds.GetAsVectorView();    // [S*D]
//            var iVals = imageFeatures.GetAsVectorView(); // [N*D]

//            int newS = S - 1 + N;
//            float[] mm = new float[newS * D];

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

//            int dst = 0;
//            for (int j = 0; j < imgPos; j++, dst++) CopyTextToken(j, dst);
//            for (int n = 0; n < N; n++, dst++) CopyImageToken(n, dst);
//            for (int j = imgPos + 1; j < S; j++, dst++) CopyTextToken(j, dst);

//            long[] am = Enumerable.Repeat(1L, newS).ToArray();
//            long[] pi = Enumerable.Range(0, newS).Select(x => (long)x).ToArray();

//            var mmEmbeds = TensorFloat.CreateFromArray(new long[] { 1, newS, D }, mm);
//            var attnMask = TensorInt64Bit.CreateFromArray(new long[] { 1, newS }, am);
//            var posIds = TensorInt64Bit.CreateFromArray(new long[] { 1, newS }, pi);

//            return (mmEmbeds, attnMask, posIds);
//        }

//        private async Task<List<long>> GreedyDecodeWithPastAsync(
//            TensorFloat initialInputsEmbeds,
//            TensorInt64Bit initialAttentionMask,
//            TensorInt64Bit initialPositionIds,
//            int maxNewTokens,
//            long eosTokenId)
//        {
//            var generated = new List<long>();

//            var past = CreateEmptyPastLikeModelInputs();

//            var (logits0, present0) = await RunDecoderAsync(
//                initialInputsEmbeds, initialAttentionMask, initialPositionIds, past
//            );

//            long nextId = ArgMaxLastToken(logits0);
//            generated.Add(nextId);
//            if (nextId == eosTokenId) return generated;

//            past = present0;

//            int curLen = (int)initialAttentionMask.Shape[1];
//            var attnList = new List<long>(Enumerable.Repeat(1L, curLen));
//            long nextPos = curLen;

//            for (int step = 1; step < maxNewTokens; step++)
//            {
//                // 다음 토큰 1개 임베딩
//                var oneEmbed = await RunEmbedAsync(new long[] { nextId }); // [1,1,D]

//                attnList.Add(1L);
//                curLen += 1;

//                var attnTensor = TensorInt64Bit.CreateFromArray(new long[] { 1, curLen }, attnList.ToArray());
//                var posTensor = TensorInt64Bit.CreateFromArray(new long[] { 1, 1 }, new long[] { nextPos });
//                nextPos += 1;

//                var (logits, present) = await RunDecoderAsync(
//                    oneEmbed, attnTensor, posTensor, past
//                );

//                nextId = ArgMaxLastToken(logits);
//                generated.Add(nextId);

//                if (nextId == eosTokenId) break;

//                past = present;
//            }

//            return generated;
//        }

//        private async Task<(TensorFloat logits, Dictionary<string, object> present)> RunDecoderAsync(
//            TensorFloat inputsEmbeds,
//            TensorInt64Bit attentionMask,
//            TensorInt64Bit positionIds,
//            Dictionary<string, object> pastKVs)
//        {
//            var binding = new LearningModelBinding(_decoderSession);

//            binding.Bind("inputs_embeds", inputsEmbeds);
//            binding.Bind("attention_mask", attentionMask);
//            binding.Bind("position_ids", positionIds);

//            foreach (var kv in pastKVs)
//                binding.Bind(kv.Key, kv.Value);

//            var result = await _decoderSession.EvaluateAsync(binding, "decode");

//            var logits = (TensorFloat)result.Outputs["logits"];

//            var present = new Dictionary<string, object>();
//            foreach (var outKey in result.Outputs.Keys)
//            {
//                if (outKey.StartsWith("present."))
//                    present[outKey.Replace("present.", "past_key_values.")] = result.Outputs[outKey];
//            }

//            return (logits, present);
//        }

//        private Dictionary<string, object> CreateEmptyPastLikeModelInputs()
//        {
//            var dict = new Dictionary<string, object>();

//            foreach (var f in _decoderSession.Model.InputFeatures)
//            {
//                if (!f.Name.StartsWith("past_key_values.")) continue;
//                if (f is not TensorFeatureDescriptor tdesc)
//                    throw new InvalidOperationException($"Unexpected feature type for {f.Name}");

//                long[] shape = tdesc.Shape.ToArray();

//                for (int i = 0; i < shape.Length; i++)
//                {
//                    if (shape[i] == -1)
//                        shape[i] = (i == 2) ? 0 : 1; // past_len 축만 0
//                }

//                long total = 1;
//                foreach (var s in shape) total *= s;

//                float[] zeros = new float[total];
//                dict[f.Name] = TensorFloat.CreateFromArray(shape, zeros);
//            }

//            return dict;
//        }

//        private static TensorFloat SoftwareBitmapToPixelValues(SoftwareBitmap bitmap, int targetW, int targetH)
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
