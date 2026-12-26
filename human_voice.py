"""Natural-sounding free voices: Chatterbox Turbo (Resemble AI, MIT licence) on an ordinary computer.

The voices in models/voices.npz belong to nobody. They were designed from written descriptions with
Qwen3-TTS (Apache 2.0), so no real person's voice is copied. English only.
"""
import numpy as np

import fal
from common import ROOT, Problem

FOLDER = ROOT / "models" / "free_engine" / "voice"
SOURCE = ("https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX/resolve/"
          "d21799bd0354adb85e348b8a0442a8405110a2cf")
FILES = {  # official SHA-256 of each file; 1.1 GB together, downloaded once
    "tokenizer.json": "3f04e34bea22f9144d1a19151154095bc9ce0430bf421304f5797e716288a906",
    "onnx/embed_tokens_fp16.onnx": "f7a7a83e91337e10add2fad054544421f9080e27b72af1aef27f339a1a66776c",
    "onnx/embed_tokens_fp16.onnx_data": "cdda886a9e58ad39059fe8f6cf5a3a628994a1a2dfc1a8b58502c252fec70327",
    "onnx/language_model_fp16.onnx": "396b35570dd1dbc5f537ffc932c3e69130ab8a09bf1390469d92338c8eae7da4",
    "onnx/language_model_fp16.onnx_data": "d730d6437126d3e232747b26e2a7adece68844f22133277ca5012298ffe36f93",
    "onnx/conditional_decoder_fp16.onnx": "cbdc0281548eb90a02fa2430647237df63fa0cb695e42b91c10b860b9b6d2230",
    "onnx/conditional_decoder_fp16.onnx_data": "c6c3e79e6ff86bc41f77381a3d67b8edaa16b13e43a2700ca8159d0894bd594a",
}
RATE, START, STOP, QUIET = 24000, 6561, 6562, 4299


def _tidy(lines):
    """Punctuation the voice understands. A line without any gets a comma, so it pauses there."""
    text = " ".join(ln if ln[-1] in ".!?,-…:;" else ln + "," for ln in lines)
    for a, b in (("…", ", "), (":", ","), (";", ","), (" - ", ", "), ("—", ", "), ("–", "-"), ("“", '"'),
                 ("”", '"'), ("‘", "'"), ("’", "'"), (" ,", ",")):
        text = text.replace(a, b)
    text = " ".join(text.split()).rstrip(", ")
    return text[0].upper() + text[1:] + ("" if text[-1] in ".!?" else ".")


class Voice:
    def __init__(self, name):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        with np.load(ROOT / "models" / "voices.npz") as z:
            names = sorted({k.split("/")[0] for k in z.files})
            if name not in names:
                raise Problem(f"Unknown free voice {name!r}. Choose from: {', '.join(names)}")
            self.manner, self.sample, self.speaker, self.tone = (
                z[f"{name}/{k}"] for k in ("manner", "sample", "speaker", "tone"))
        for f, sha in FILES.items():
            fal.model_file(FOLDER / f, f"{SOURCE}/{f}", sha, "the free voice")

        def load(part, threads=0):
            o = ort.SessionOptions()
            o.log_severity_level, o.intra_op_num_threads = 3, threads
            return ort.InferenceSession(str(FOLDER / "onnx" / f"{part}_fp16.onnx"), o,
                                        providers=["CPUExecutionProvider"])
        self.words = Tokenizer.from_file(str(FOLDER / "tokenizer.json"))
        self.embed, self.think, self.sing = load("embed_tokens", 1), load("language_model"), load("conditional_decoder")

    def say(self, lines, seed=1, heat=0.8, top_k=1000, top_p=0.95, no_repeat=1.2):
        """Speaks the lines in one go, so the melody runs naturally from one to the next."""
        rng = np.random.default_rng(seed)
        kinds = {i.name: np.float16 if "float16" in i.type else np.float32 for i in self.think.get_inputs()}

        def embed(ids):
            return self.embed.run(None, {"input_ids": np.array([ids], np.int64)})[0].astype(kinds["inputs_embeds"])
        x = np.concatenate([self.manner.astype(kinds["inputs_embeds"]), embed(self.words.encode(_tidy(lines)).ids)], 1)
        memory = {k: np.zeros((1, 16, 0, 64), t) for k, t in kinds.items() if "past_key" in k}
        place, sounds = np.arange(x.shape[1], dtype=np.int64)[None], [START]
        for _ in range(1000):  # 40 seconds at most
            odds, *new = self.think.run(None, {"inputs_embeds": x, "position_ids": place, **memory,
                                               "attention_mask": np.ones((1, place[0, -1] + 1), np.int64)})
            odds = odds[0, -1].astype(np.float64)
            used = np.unique(sounds)
            odds[used] = np.where(odds[used] < 0, odds[used] * no_repeat, odds[used] / no_repeat)
            best = np.argsort(-odds)[:top_k]
            p = np.exp((odds[best] - odds[best[0]]) / heat)
            p /= p.sum()
            p *= np.cumsum(p) - p < top_p
            sounds.append(int(rng.choice(best, p=p / p.sum())))
            if sounds[-1] == STOP:
                break
            x, place, memory = embed(sounds[-1:]), place[:, -1:] + 1, dict(zip(memory, new))
        said = [s for s in sounds if s < START] + [QUIET] * 3
        kinds = {i.name: np.float16 if "float16" in i.type else np.float32 for i in self.sing.get_inputs()}
        return self.sing.run(None, {
            "speech_tokens": np.concatenate([self.sample, np.array([said], np.int64)], 1),
            "speaker_embeddings": self.speaker.astype(kinds["speaker_embeddings"]),
            "speaker_features": self.tone.astype(kinds["speaker_features"])})[0].reshape(-1).astype(np.float32)
