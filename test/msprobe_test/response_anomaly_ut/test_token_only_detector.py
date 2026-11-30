# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Barrier
import types
import unittest
from unittest.mock import patch
import weakref
import zipfile

import numpy as np

from msprobe.core.common.log import logger
from msprobe.response_anomaly import DetectionResult, ILLDetector, analyze_output_anomaly
from msprobe.response_anomaly._rare_chars import (
    DEFAULT_MODEL_PATH,
    check_read_dir,
    check_read_file,
    load_safe_npz,
)
from msprobe.response_anomaly._repetition import FEATS, RepetitionDetector, SEP, _describe
from msprobe.response_anomaly._vocab import _parse_spec


FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
CORPORA_THINK_END = {"qwen3": 151668, "glm": 154842, "dsv4": None}


def _byte_encoder():
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rem = [b for b in range(256) if b not in bs]
    return {b: chr(c) for b, c in zip(bs + rem, bs + [256 + i for i in range(len(rem))])}


def _make_bytelevel_spec(extra_pieces=(), special_tokens=("</think>",)):
    be = _byte_encoder()
    vocab = {be[b]: b for b in range(256)}
    nxt = 256
    for piece in extra_pieces:
        if piece not in vocab:
            vocab[piece] = nxt
            nxt += 1
    added = []
    for sp in special_tokens:
        if sp in vocab:
            tid = vocab[sp]
        else:
            tid = nxt
            nxt += 1
        added.append({"id": tid, "content": sp, "special": True})
    return {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added,
        "decoder": {"type": "ByteLevel"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
    }


def _pools(tables):
    norm = tables["norm"]
    ids = np.arange(len(norm))
    word = ids[
        (norm > 0)
        & tables["letter"]
        & ~tables["marker"]
        & ~tables["send"]
        & (tables["run_char"] < 0)
        & (tables["chars"] >= 3)
        & (tables["chars"] <= 8)
    ]
    marker = ids[tables["marker"] & ~tables["send"]]
    end = ids[tables["send"] & (norm == SEP) & (tables["chars"] <= 2)]
    run = ids[(tables["run_char"] >= 0) & (tables["chars"] >= 8) & (norm == SEP)]
    return word, marker, end, run


def _make_repetition_seq(corpus, kind, seed, tables):
    rng = np.random.default_rng(seed)
    word, marker, end, run = _pools(tables)

    def text(n):
        out = rng.choice(word, n)
        out[rng.random(n) < 1 / 15] = rng.choice(end)
        return out

    pre = text(int(rng.integers(300, 1200)))
    if kind == "random":
        return text(6000)
    if kind.startswith("loop"):
        period = int(kind[4:])
        return np.concatenate([pre, np.tile(text(period), 4000 // period + 3)])[:5000]
    if kind.startswith("noisy"):
        period = int(kind[5:])
        seg, copies = text(period), []
        for _ in range(5000 // period + 2):
            copy = seg.copy()
            copy[rng.integers(0, period)] = rng.choice(word)
            copies.append(copy)
        return np.concatenate([pre, *copies])[:6000]
    if kind == "run":
        return np.concatenate([pre, np.repeat(rng.choice(run), 120), text(500)])
    if kind in ("circling", "restate"):
        words, marks = rng.choice(word, 12, replace=False), rng.choice(marker, 3)
        fresh = iter(rng.permutation(np.setdiff1d(word, words)))
        body = []
        for _ in range(600):
            sentence = list(rng.permutation(words if kind == "circling" else np.r_[words, next(fresh)]))
            sentence.insert(int(rng.integers(0, len(sentence))), rng.choice(marks))
            body += sentence + [end[0]]
        limit = 7000 if kind == "circling" else 9000
        return np.concatenate([pre, np.array(body)])[:limit]
    if kind == "answer":
        draft, seg = text(700), text(60)
        think_end = CORPORA_THINK_END[corpus] if CORPORA_THINK_END[corpus] is not None else end[0]
        return np.concatenate([pre, draft, draft[:300], [think_end], draft, np.tile(seg, 40)])
    raise ValueError(kind)


class TestRareCharDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = os.path.join(FIXTURES_DIR, "rare_chars_golden.json")
        with open(fixture, encoding="utf-8") as f:
            data = json.load(f)
        cls.model_sha256 = data["model_sha256"]
        cls.golden = data["cases"]
        cls._tmp = tempfile.TemporaryDirectory()
        cls.detectors = {}
        cls.tok_dirs = {}
        for corpus, info in data["mini_tokenizers"].items():
            d = os.path.join(cls._tmp.name, corpus)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
                json.dump(info["tokenizer_json"], f)
            cls.tok_dirs[corpus] = d
            cls.detectors[corpus] = ILLDetector(d)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_model_asset_integrity(self):
        self.assertLess(os.path.getsize(DEFAULT_MODEL_PATH), 500000)
        with open(DEFAULT_MODEL_PATH, "rb") as f:
            self.assertEqual(hashlib.sha256(f.read()).hexdigest(), self.model_sha256)

    def test_frozen_alerts_and_gb_scores(self):
        for case in self.golden:
            with self.subTest(case=case["name"]):
                detector = self.detectors[case["corpus"]]
                tokens = np.asarray(case["tokens"], np.int64)
                exp_at, exp_reason = case["expected"]["intercept"]
                res = detector.detect(tokens)
                self.assertEqual((res.fired_at, res.reason), (exp_at, exp_reason))
                if exp_at >= 0:
                    self.assertTrue(res.is_ill)
                    self.assertEqual(res.ill_type, 1)
                else:
                    self.assertFalse(res.is_ill)
                    self.assertEqual(res.ill_type, 0)
                features = detector.rare_detector.record_features(tokens)
                for pos, expected in case["gb_scores"].items():
                    self.assertAlmostEqual(float(features["gb"][int(pos)]), expected, places=12)

    def test_empty_single_last_and_split_utf8(self):
        detector = self.detectors["qwen3"]
        token_bytes = detector.rare_detector.tables["bytes"]
        lone = token_bytes.index(b"\x80")
        space = token_bytes.index(b" ")
        self.assertEqual(detector.detect([]), DetectionResult())
        self.assertEqual(len(detector.rare_detector.record_features([])["gb"]), 0)
        self.assertEqual(detector.detect([0]), DetectionResult())
        self.assertEqual(
            detector.detect([lone]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8"),
        )
        self.assertEqual(
            detector.detect([space, lone]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8"),
        )
        self.assertEqual(
            detector.detect([lone, space]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8"),
        )

        split = [token_bytes.index(bytes([b])) for b in "\u4e2d".encode("utf-8")]
        features = detector.rare_detector.record_features(split)
        self.assertFalse(features["bad_utf8"].any())
        self.assertEqual(detector.detect(split), DetectionResult())

    def test_think_boundary_and_removed_public_params(self):
        detector = self.detectors["qwen3"]
        features = detector.rare_detector.record_features([0, detector.think_end, 0])
        np.testing.assert_array_equal(features["answer"], [False, True, True])
        dsv4_features = self.detectors["dsv4"].rare_detector.record_features([0, 1])
        np.testing.assert_array_equal(dsv4_features["answer"], [True, True])
        self.assertIsNotNone(self.detectors["glm"].think_end)
        self.assertIsNone(self.detectors["dsv4"].think_end)

        # Public API no longer exposes tier, think_end, repetition_config, rare_chars_model_path, or tool_call_markers.
        for bad_kwargs in (
            {"think_end": None},
            {"think_end": 1},
            {"repetition_config": {"components": []}},
            {"rare_chars_model_path": DEFAULT_MODEL_PATH},
            {"tool_call_markers": None},
        ):
            with self.subTest(init_kwargs=bad_kwargs), self.assertRaises(TypeError):
                ILLDetector(self.tok_dirs["qwen3"], **bad_kwargs)
            with self.subTest(fn_kwargs=bad_kwargs), self.assertRaises(TypeError):
                analyze_output_anomaly([0], self.tok_dirs["qwen3"], **bad_kwargs)
        with self.assertRaises(TypeError):
            detector.detect([0], tier="intercept")
        with self.assertRaises(TypeError):
            detector.detector([0], tier="intercept")
        with self.assertRaises(TypeError):
            detector.run([[0]], tier="intercept")
        with self.assertRaises(TypeError):
            analyze_output_anomaly([0], self.tok_dirs["qwen3"], tier="intercept")

    def test_out_of_box_tokenizer_json_dir_and_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            spm_vocab = [
                ["<unk>", 0.0],
                ["<s>", 0.0],
                ["</s>", 0.0],
                ["\u2581the", -1.0],
                ["\u2581answer", -1.2],
                ["\u2581is", -1.1],
                [".", -1.5],
                ["\u9192", -9.0],
            ] + [[f"<0x{b:02X}>", -6.0] for b in range(256)]
            spm_spec = {
                "model": {"type": "Unigram", "vocab": spm_vocab, "unk_id": 0},
                "added_tokens": [
                    {"id": 0, "content": "<unk>", "special": True},
                    {"id": 1, "content": "<s>", "special": True},
                    {"id": 2, "content": "</s>", "special": True},
                    {"id": len(spm_vocab), "content": "</think>", "special": True},
                ],
                "decoder": {
                    "type": "Sequence",
                    "decoders": [
                        {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                        {"type": "ByteFallback"},
                    ],
                },
            }
            model_dir = os.path.join(tmp, "spm_model")
            os.makedirs(model_dir)
            spm_json = os.path.join(model_dir, "tokenizer.json")
            with open(spm_json, "w", encoding="utf-8") as f:
                json.dump(spm_spec, f)

            det_json = ILLDetector(spm_json)
            det_dir = ILLDetector(model_dir)
            self.assertEqual(det_json.think_end, len(spm_vocab))
            self.assertEqual(det_dir.think_end, len(spm_vocab))

            zhong = [8 + b for b in "\u4e2d".encode("utf-8")]
            self.assertEqual(det_dir.detect([3, 4, 5] + zhong + [6]), DetectionResult())
            bad_utf8_res = DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8")
            self.assertEqual(det_dir.detect([3, 8 + 0x80, 4]), bad_utf8_res)
            self.assertEqual(analyze_output_anomaly([3, 8 + 0x80, 4], model_dir), [[True, 1]])
            self.assertEqual(
                analyze_output_anomaly([3, 8 + 0x80, 4], model_dir, return_detail=True),
                [bad_utf8_res],
            )

            seq = [3, 4, 5] * 60 + [len(spm_vocab)] + [3, 4, 5] * 60 + [7, 6]
            res_json = det_json.rare_detector.detect(seq)
            self.assertEqual(res_json[1], "gb>3.85 & letter")
            self.assertEqual(det_dir.rare_detector.detect(seq), res_json)

            class MockBackend:
                @staticmethod
                def to_str():
                    return json.dumps(spm_spec)

            class MockFastTokenizer:
                backend_tokenizer = MockBackend()
                all_special_ids = [0, 1, 2]

            self.assertEqual(ILLDetector(MockFastTokenizer()).rare_detector.detect(seq), res_json)

            class MockTiktoken:
                mergeable_ranks = {b" hello": 0, b" world": 1, b"\x80": 2, "\u9f98".encode("utf-8"): 3}
                _special_tokens = {"<|endoftext|>": 4, "</think>": 5}

            det_tk = ILLDetector(MockTiktoken())
            self.assertEqual(det_tk.think_end, 5)
            self.assertEqual(
                det_tk.detect([0, 2, 1]),
                DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8"),
            )

            class MockVocabTokenizer:
                all_special_ids = [0, 3]

                @staticmethod
                def get_vocab():
                    return {"<pad>": 0, "\u2581hello": 1, "\u2581world": 2, "</think>": 3, "\u9192": 4, ".": 5}

            det_vocab = ILLDetector(MockVocabTokenizer())
            self.assertEqual(det_vocab.think_end, 3)
            seq_v = [1, 2] * 80 + [3] + [1, 2] * 80 + [4, 5]
            self.assertEqual(det_vocab.rare_detector.detect(seq_v)[1], "gb>3.85 & letter")


class TestRepetitionDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detectors = {}
        for corpus, think_end in CORPORA_THINK_END.items():
            npz_path = os.path.join(FIXTURES_DIR, f"{corpus}.npz")
            cls.detectors[corpus] = RepetitionDetector.from_npz(npz_path, think_end=think_end)
        fixture = os.path.join(FIXTURES_DIR, "repetition_golden.json")
        with open(fixture, encoding="utf-8") as f:
            cls.golden = json.load(f)["cases"]

    def test_fixture_npz_sizes(self):
        for corpus in CORPORA_THINK_END:
            path = os.path.join(FIXTURES_DIR, f"{corpus}.npz")
            self.assertLess(os.path.getsize(path), 500000)

    def test_frozen_alerts_and_features(self):
        for case in self.golden:
            with self.subTest(corpus=case["corpus"], kind=case["kind"]):
                detector = self.detectors[case["corpus"]]
                tokens = _make_repetition_seq(case["corpus"], case["kind"], case["seed"], detector.tables)
                self.assertEqual(len(tokens), case["token_count"])
                self.assertEqual(detector.detect(tokens), tuple(case["expected"]["intercept"]))
                bnd, features = detector.record_features(tokens)
                self.assertEqual(int(bnd[-1]), case["last_boundary"])
                for name, expected in case["features"].items():
                    self.assertEqual(float(features[-1, FEATS.index(name)]), expected)

    def test_empty_single_and_block_boundaries(self):
        detector = self.detectors["qwen3"]
        vocab_size = len(detector.tables["norm"])
        for n, expected in ((0, []), (1, [1]), (63, [63]), (64, [64]), (65, [64, 65])):
            with self.subTest(n=n):
                tokens = np.arange(n, dtype=np.int64) % vocab_size
                bnd, features = detector.record_features(tokens)
                self.assertEqual(bnd.tolist(), expected)
                self.assertEqual(features.shape, (len(expected), len(FEATS)))
                self.assertEqual(detector.detect(tokens), (-1, ""))

    def test_external_npz_and_think_metadata(self):
        source = self.detectors["qwen3"]
        case = next(c for c in self.golden if c["corpus"] == "qwen3" and c["kind"] == "loop40")
        tokens = _make_repetition_seq("qwen3", case["kind"], case["seed"], source.tables)
        expected = tuple(case["expected"]["intercept"])
        data = {k: v for k, v in source.tables.items() if not k.startswith("_")}
        with tempfile.TemporaryDirectory() as tmp:
            plain = os.path.join(tmp, "plain.npz")
            np.savez(plain, **data)
            with self.assertRaisesRegex(ValueError, "think_end"):
                RepetitionDetector.from_npz(plain)
            detector = RepetitionDetector.from_npz(plain, think_end=151668)
            self.assertEqual(detector.detect(tokens), expected)

            described = os.path.join(tmp, "described.npz")
            np.savez(described, **data, chat=np.array(False), think_end=np.array(151668))
            detector = RepetitionDetector.from_npz(described)
            self.assertEqual(detector.think_end, 151668)
            self.assertEqual(detector.detect(tokens), expected)

            chat = os.path.join(tmp, "chat.npz")
            np.savez(chat, **data, chat=np.array(True), think_end=np.array(-1))
            self.assertIsNone(RepetitionDetector.from_npz(chat).think_end)

    def test_invalid_npz_vocab(self):
        data = {k: v for k, v in self.detectors["qwen3"].tables.items() if not k.startswith("_")}
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.npz")
            np.savez(missing, **{k: v for k, v in data.items() if k != "marker"})
            with self.assertRaisesRegex(ValueError, "missing marker"):
                RepetitionDetector.from_npz(missing, think_end=151668)
            invalid = os.path.join(tmp, "invalid.npz")
            np.savez(invalid, **dict(data, chars=np.zeros(1, np.int16)))
            with self.assertRaisesRegex(ValueError, "invalid chars"):
                RepetitionDetector.from_npz(invalid, think_end=151668)

    def test_pure_python_bytelevel_vocab_builder(self):
        spec = _make_bytelevel_spec(extra_pieces=("wait", "----"), special_tokens=("</think>",))
        vocab = spec["model"]["vocab"]
        wait_id = vocab["wait"]
        run_id = vocab["----"]
        think_id = spec["added_tokens"][0]["id"]
        a_id = vocab["a"]

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tokenizer.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(spec, f)
            det = ILLDetector(path)

        built = det.repetition_detector.tables
        self.assertEqual(set(built), {"norm", "letter", "chars", "ws", "run_char", "marker", "send"})
        self.assertTrue(all(value.dtype.kind in "biuf" for value in built.values()))
        self.assertTrue(built["marker"][wait_id])
        self.assertEqual(int(built["run_char"][run_id]), ord("-"))
        self.assertEqual(int(built["chars"][run_id]), 4)
        self.assertGreater(built["norm"][think_id], 0)
        self.assertFalse(built["send"][think_id])
        self.assertEqual(det.think_end, think_id)

        self.assertEqual(
            det.detect([a_id] * 200),
            DetectionResult(is_ill=True, ill_type=3, fired_at=128, reason="vllm[32,2000]x3"),
        )

    def test_repeated_calls_are_stateless(self):
        detector = self.detectors["qwen3"]
        run = _make_repetition_seq("qwen3", "run", 1, detector.tables)
        random = _make_repetition_seq("qwen3", "random", 1, detector.tables)
        expected = detector.detect(run)
        self.assertEqual(detector.detect(random), (-1, ""))
        self.assertEqual(detector.detect(run), expected)


class TestUnifiedILLDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        spec = _make_bytelevel_spec(extra_pieces=("wait", "----"), special_tokens=("</think>",))
        cls.tok_path = os.path.join(cls._tmp.name, "tokenizer.json")
        with open(cls.tok_path, "w", encoding="utf-8") as f:
            json.dump(spec, f)
        cls.vocab = spec["model"]["vocab"]
        cls.be = _byte_encoder()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_detection_result_defaults(self):
        res = DetectionResult()
        self.assertFalse(res.is_ill)
        self.assertEqual(res.ill_type, 0)
        self.assertEqual(res.fired_at, -1)
        self.assertEqual(res.reason, "")

    def test_earliest_fired_at_and_tie_break(self):
        det = ILLDetector(self.tok_path)
        a_id = self.vocab["a"]
        space_id = self.vocab[self.be[ord(" ")]]
        lone_id = self.vocab[self.be[0x80]]

        # rare_chars fires at 1; repetition fires at 128 -> rare_chars (1) wins.
        rare_first = [lone_id] + [a_id] * 200
        self.assertEqual(
            det.detect(rare_first),
            DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8"),
        )

        # repetition fires at 128; rare_chars fires at 201 -> repetition (3) wins.
        rep_first = [a_id] * 200 + [lone_id]
        self.assertEqual(
            det.detect(rep_first),
            DetectionResult(is_ill=True, ill_type=3, fired_at=128, reason="vllm[32,2000]x3"),
        )

        # Both fire at exactly 128 -> rare_chars (1) wins tie.
        tie_seq = [a_id] * 96 + [space_id] * 31 + [lone_id]
        self.assertEqual(len(tie_seq), 128)
        self.assertEqual(det.rare_detector.detect(tie_seq), (128, "bad_utf8"))
        self.assertEqual(det.repetition_detector.detect(tie_seq), (128, "vllm[32,2000]x3"))
        self.assertEqual(
            det.detect(tie_seq),
            DetectionResult(is_ill=True, ill_type=1, fired_at=128, reason="bad_utf8"),
        )

    def test_analyze_batch_alias_cache_and_validation(self):
        det1 = ILLDetector(self.tok_path)
        det2 = ILLDetector(self.tok_path)
        self.assertIs(det1.rare_detector.tables, det2.rare_detector.tables)
        self.assertIs(det1.repetition_detector.tables, det2.repetition_detector.tables)

        a_id = self.vocab["a"]
        lone_id = self.vocab[self.be[0x80]]
        clean = [a_id, self.vocab["b"], self.vocab["c"]]
        rep = [a_id] * 200
        rare = [lone_id]

        self.assertEqual(det1.detector(clean), DetectionResult())
        batch = [clean, rare, rep]
        expected_pairs = [[False, 0], [True, 1], [True, 3]]
        expected_details = [
            DetectionResult(),
            DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8"),
            DetectionResult(is_ill=True, ill_type=3, fired_at=128, reason="vllm[32,2000]x3"),
        ]
        self.assertEqual(det1.run(batch), expected_pairs)
        self.assertEqual(det1.run(batch, return_detail=True), expected_details)
        self.assertEqual(analyze_output_anomaly(batch, self.tok_path), expected_pairs)
        self.assertEqual(analyze_output_anomaly(batch, self.tok_path, return_detail=True), expected_details)
        self.assertEqual(analyze_output_anomaly([], self.tok_path), [[False, 0]])
        self.assertEqual(analyze_output_anomaly([], self.tok_path, return_detail=True), [DetectionResult()])
        self.assertEqual(analyze_output_anomaly([[]], self.tok_path), [[False, 0]])
        self.assertEqual(analyze_output_anomaly([[]], self.tok_path, return_detail=True), [DetectionResult()])
        self.assertEqual(
            analyze_output_anomaly(np.asarray(rep, dtype=np.int64), self.tok_path),
            [[True, 3]],
        )
        self.assertEqual(
            analyze_output_anomaly(np.asarray(rep, dtype=np.int64), self.tok_path, return_detail=True),
            [expected_details[2]],
        )

        with self.assertRaises(ValueError):
            det1.detect([-1])
        with self.assertRaises(ValueError):
            det1.detect([det1.vocab_size])
        with self.assertRaises(ValueError):
            det1.detect([[a_id]])

    def test_tokenizer_fallbacks_configs_and_edge_cases(self):
        det_path = ILLDetector(Path(self.tok_path))
        self.assertIsNotNone(det_path.think_end)

        a_id = self.vocab["a"]
        arr_2d = np.tile([a_id], (2, 200))
        res_2d = analyze_output_anomaly(arr_2d, Path(self.tok_path))
        self.assertEqual(res_2d, [[True, 3], [True, 3]])
        res_2d_detail = analyze_output_anomaly(arr_2d, Path(self.tok_path), return_detail=True)
        self.assertEqual(len(res_2d_detail), 2)
        self.assertTrue(all(r.ill_type == 3 for r in res_2d_detail))

        class DirectTokenizer:
            @staticmethod
            def get_vocab_size():
                return 4

            @staticmethod
            def to_str():
                return json.dumps({
                    "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 3}},
                    "added_tokens": [],
                    "decoder": None,
                })

        det_direct = ILLDetector(DirectTokenizer())
        self.assertEqual(det_direct.vocab_size, 4)
        self.assertEqual(det_direct.detect([0, 1, 3]), DetectionResult())

        class SlottedByteLevelVocab:
            __slots__ = ()

            @staticmethod
            def get_vocab():
                return {"\u0120hello": 0, "\u0120world": 1}

        self.assertEqual(ILLDetector(SlottedByteLevelVocab()).detect([0, 1]), DetectionResult())

        class PlainVocab:
            @staticmethod
            def get_vocab():
                return {"hello": 0, "world": 1}

        self.assertEqual(ILLDetector(PlainVocab()).detect([0, 1]), DetectionResult())

        class EmptyVocab:
            @staticmethod
            def get_vocab():
                return {}

        with self.assertRaises(ValueError):
            ILLDetector(EmptyVocab())
        with self.assertRaises(ValueError):
            ILLDetector(object())
        with self.assertRaises(ValueError):
            _parse_spec({"model": {"vocab": None}})
        with self.assertRaises(ValueError):
            _parse_spec({"model": {"type": "BPE", "vocab": {"\u4e2d": 0}}, "decoder": {"type": "ByteLevel"}})

        spm_bad_hex = {
            "model": {"type": "Unigram", "vocab": [["<0xZZ>", -1.0], ["\u2581ok", -1.0]]},
            "decoder": {"type": "Sequence", "decoders": [{"type": "Metaspace"}, {"type": "ByteFallback"}]},
        }
        chunks, _, _, _, _ = _parse_spec(spm_bad_hex)
        self.assertEqual(chunks[0], b"<0xZZ>")

        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = os.path.join(tmp, "with_cfg")
            os.makedirs(cfg_dir)
            base_spec = _make_bytelevel_spec(special_tokens=())
            with open(os.path.join(cfg_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
                json.dump(base_spec, f)
            with open(os.path.join(cfg_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "added_tokens_decoder": {
                            "0": {"content": "<pad>", "special": True},
                            "1": {"content": "</think>", "special": True},
                        }
                    },
                    f,
                )
            det_cfg = ILLDetector(cfg_dir)
            self.assertEqual(det_cfg.think_end, 1)

            auto_dir = os.path.join(tmp, "auto_fallback")
            os.makedirs(auto_dir)
            with open(os.path.join(auto_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({"added_tokens_decoder": {"1": {"content": "</think>", "special": True}}}, f)
            fake_transformers = types.ModuleType("transformers")
            observed_kwargs = {}

            class FakeAutoTokenizer:
                @staticmethod
                def from_pretrained(path, trust_remote_code=True, local_files_only=False):
                    observed_kwargs["trust_remote_code"] = trust_remote_code
                    observed_kwargs["local_files_only"] = local_files_only
                    return PlainVocab()

            fake_transformers.AutoTokenizer = FakeAutoTokenizer
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                det_auto = ILLDetector(auto_dir)
                self.assertEqual(det_auto.think_end, 1)
                self.assertIs(observed_kwargs["trust_remote_code"], False)
                self.assertIs(observed_kwargs["local_files_only"], True)

            custom_code_dir = os.path.join(tmp, "custom_code_fallback")
            os.makedirs(custom_code_dir)

            class RejectCustomCodeAutoTokenizer:
                @staticmethod
                def from_pretrained(path, trust_remote_code=True, local_files_only=False):
                    if not trust_remote_code:
                        raise ValueError("Loading this tokenizer requires trust_remote_code=True.")
                    return PlainVocab()

            fake_transformers.AutoTokenizer = RejectCustomCodeAutoTokenizer
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                with self.assertRaisesRegex(ValueError, "trust_remote_code=False"):
                    ILLDetector(custom_code_dir)

            class OtherValueErrorAutoTokenizer:
                @staticmethod
                def from_pretrained(path, trust_remote_code=True, local_files_only=False):
                    raise ValueError("unrecognized model architecture")

            fake_transformers.AutoTokenizer = OtherValueErrorAutoTokenizer
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                with self.assertRaisesRegex(ValueError, "unrecognized model architecture"):
                    ILLDetector(custom_code_dir)

        with self.assertRaises(ValueError):
            RepetitionDetector(det_path.repetition_detector.tables, config={"components": [{"kind": "BAD"}]})
        with self.assertRaises(ValueError):
            _describe({"kind": "BAD"})
        with self.assertRaises(ValueError):
            det_path.rare_detector.record_features([[0]])
        with self.assertRaises(ValueError):
            det_path.repetition_detector.record_features([[0]])
        with self.assertRaises(ValueError):
            det_path.repetition_detector.record_features([-1])
        with self.assertRaises(ValueError):
            RepetitionDetector.from_npz(os.path.join(FIXTURES_DIR, "qwen3.npz"), think_end=True)

    def test_path_and_npz_security_checks(self):
        with self.assertRaises(FileNotFoundError):
            ILLDetector("/nonexistent/msprobe/tokenizer.json")
        with self.assertRaises(FileNotFoundError):
            check_read_dir("/nonexistent/msprobe/dir")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                check_read_file(tmp)
            with self.assertRaises(ValueError):
                check_read_dir(self.tok_path)
            with self.assertRaises(ValueError):
                check_read_file(self.tok_path, max_size=4)
            with patch("os.access", return_value=False):
                with self.assertRaises(PermissionError):
                    check_read_file(self.tok_path)
                with self.assertRaises(PermissionError):
                    check_read_dir(tmp)
            long_name = os.path.join(tmp, "x" * 300)
            with patch("os.path.exists", return_value=True), patch("os.path.realpath", return_value=long_name):
                with self.assertRaises(ValueError):
                    check_read_file(long_name)
            long_dir = "/" + "d" * 5000
            with patch("os.path.exists", return_value=True), patch("os.path.realpath", return_value=long_dir):
                with self.assertRaises(ValueError):
                    check_read_dir(long_dir)

            link_path = os.path.join(tmp, "tok_link.json")
            try:
                os.symlink(self.tok_path, link_path)
            except OSError:
                link_path = None
            if link_path is not None:
                with patch.object(logger, "warning") as mock_warn:
                    resolved = check_read_file(link_path)
                    self.assertEqual(resolved, os.path.realpath(self.tok_path))
                    self.assertTrue(mock_warn.called)

            bad_trav = os.path.join(tmp, "trav.npz")
            with zipfile.ZipFile(bad_trav, "w") as zf:
                zf.writestr("../evil.npy", b"1234")
            with self.assertRaises(ValueError):
                load_safe_npz(bad_trav)

            too_many = os.path.join(tmp, "many.npz")
            with zipfile.ZipFile(too_many, "w") as zf:
                for idx in range(70):
                    zf.writestr(f"a{idx}.npy", b"1")
            with self.assertRaises(ValueError):
                load_safe_npz(too_many)

            big_npz = os.path.join(tmp, "big.npz")
            np.savez(big_npz, x=np.zeros(32, dtype=np.int64))
            with self.assertRaises(ValueError):
                load_safe_npz(big_npz, max_size=16)


class TestDualModeCompatibility(unittest.TestCase):
    """验证默认无 logprob 模式与 master 原版 logprob 模式的双模式路由及全量兼容。"""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        spec = _make_bytelevel_spec(extra_pieces=("wait", "----"), special_tokens=("</think>",))
        cls.model_dir = os.path.join(cls._tmp.name, "qwen3-demo")
        os.makedirs(cls.model_dir, exist_ok=True)
        cls.tok_path = os.path.join(cls.model_dir, "tokenizer.json")
        with open(cls.tok_path, "w", encoding="utf-8") as f:
            json.dump(spec, f)

        spec2 = _make_bytelevel_spec(extra_pieces=("hello",), special_tokens=("</think>",))
        cls.model_dir_2 = os.path.join(cls._tmp.name, "glm-demo")
        os.makedirs(cls.model_dir_2, exist_ok=True)
        with open(os.path.join(cls.model_dir_2, "tokenizer.json"), "w", encoding="utf-8") as f:
            json.dump(spec2, f)

        cls.vocab = spec["model"]["vocab"]
        cls.be = _byte_encoder()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_default_token_only_signatures_and_details(self):
        a_id = self.vocab["a"]
        b_id = self.vocab["b"]
        lone_id = self.vocab[self.be[0x80]]
        clean = [a_id, b_id, self.vocab["c"]]
        rare = [a_id, lone_id]
        rep = [a_id] * 200

        # 1) 1D 与 2D 默认位置调用（不传 topk_logprobs）
        self.assertEqual(analyze_output_anomaly(clean, self.model_dir), [[False, 0]])
        self.assertEqual(analyze_output_anomaly(rare, self.model_dir), [[True, 1]])
        self.assertEqual(analyze_output_anomaly(rep, self.model_dir), [[True, 3]])
        self.assertEqual(
            analyze_output_anomaly([clean, rare, rep], self.model_dir),
            [[False, 0], [True, 1], [True, 3]],
        )

        # 2) return_detail=True 保留 fired_at 与 reason
        details = analyze_output_anomaly([clean, rare, rep], self.model_dir, return_detail=True)
        self.assertEqual(details[0], DetectionResult(is_ill=False, ill_type=0, fired_at=-1, reason=""))
        self.assertEqual(details[1], DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8"))
        self.assertEqual(
            details[2],
            DetectionResult(is_ill=True, ill_type=3, fired_at=128, reason="vllm[32,2000]x3"),
        )

        # 3) 关键字传参（不再支持未文档化的 model_or_tokenizer 别名）
        self.assertEqual(
            analyze_output_anomaly(tokens=rare, model_configs=self.tok_path),
            [[True, 1]],
        )
        with self.assertRaises(TypeError):
            analyze_output_anomaly(tokens=rep, model_or_tokenizer=self.model_dir)

        # 4) 批量多模型路径与 dict model_configs
        self.assertEqual(
            analyze_output_anomaly([rare, [0, 1]], [self.model_dir, {"model_path": self.model_dir_2}]),
            [[True, 1], [False, 0]],
        )

    def test_master_logprob_mode_regression_and_legacy_semantics(self):
        # 构造覆盖 master 全部分类的 logprob 测试样本：
        # 0: 正常; 1: 生僻字(top1_logp < -6, len < stride); 2: 乱码; 3: 重复; 4: NaN
        seq_normal = list(range(1000, 1200))
        lp_normal = [{1000 + j: -0.1 * j for j in range(20)} for _ in range(len(seq_normal))]

        seq_rare_short = [1000] * 10
        lp_rare_short = [{1000: -8.0, 1001: -9.0} for _ in range(len(seq_rare_short))]

        seq_garbled = [1000] * 128
        lp_garbled = [{1000 + j: -10.0 for j in range(20)} for _ in range(len(seq_garbled))]

        seq_rep = [1000] * 1000
        lp_rep = [{1000: -0.01, 1001: -0.1} for _ in range(len(seq_rep))]

        seq_nan = [1000] * 10
        lp_nan = [{1000: float("nan"), 1001: -0.1} for _ in range(len(seq_nan))]

        # 1) master 经典 3 参数位置调用（包含 Qwen3-30B-A3B 与 None）
        self.assertEqual(
            analyze_output_anomaly(
                [lp_normal, lp_rare_short, lp_garbled, lp_rep, lp_nan],
                [seq_normal, seq_rare_short, seq_garbled, seq_rep, seq_nan],
                ["Qwen3-30B-A3B", None, None, "Qwen3-30B-A3B", None],
            ),
            [[False, 0], [True, 1], [True, 2], [True, 3], [True, 4]],
        )

        # 2) master 关键字调用，以及默认位置 + topk_logprobs 关键字调用
        self.assertEqual(
            analyze_output_anomaly(topk_logprobs=[lp_garbled], tokens=[seq_garbled], model_configs=[None]),
            [[True, 2]],
        )
        self.assertEqual(
            analyze_output_anomaly([seq_nan], [None], topk_logprobs=[lp_nan]),
            [[True, 4]],
        )

        # 3) 空 batch 兼容性
        self.assertEqual(analyze_output_anomaly([], [], []), [])
        self.assertEqual(analyze_output_anomaly([], []), [])

        # 4) 显式传空 [] 或 None logprobs 保持 PR #1177 前（3dba894）传统语义：返回正常结果，不回退纯 Token 检测
        a_id = self.vocab["a"]
        lone_id = self.vocab[self.be[0x80]]
        self.assertEqual(
            analyze_output_anomaly(
                [None, lp_garbled, []],
                [[a_id, lone_id], seq_garbled, [a_id] * 256],
                [self.model_dir, "Qwen3-30B-A3B", self.tok_path],
            ),
            [[False, 0], [True, 2], [False, 0]],
        )
        self.assertEqual(analyze_output_anomaly([None], [[1000]], ["Qwen3-30B-A3B"]), [[False, 0]])
        self.assertEqual(analyze_output_anomaly([[]], [[1000] * 256], [self.model_dir]), [[False, 0]])

        det_legacy = ILLDetector()
        self.assertEqual(det_legacy.detector(None, [1000], "Qwen3-30B-A3B"), DetectionResult())
        self.assertEqual(det_legacy.run([None], [[1000]], ["Qwen3-30B-A3B"]), [[False, 0]])
        self.assertEqual(det_legacy.run([[]], [[1000] * 256], [self.model_dir]), [[False, 0]])

        # 5) 传统批量 run() 委托 self.detector()，与 3dba894 子类重写语义一致
        class CustomDetector(ILLDetector):
            def detector(self, topk_logprobs, tokens, model_config=None):
                return DetectionResult(is_ill=True, ill_type=3)

        self.assertEqual(CustomDetector().run([lp_nan], [seq_nan], [None]), [[True, 3]])

    def test_ill_detector_dual_init_and_routing(self):
        a_id = self.vocab["a"]
        lone_id = self.vocab[self.be[0x80]]
        import msprobe.response_anomaly as ra_pkg

        resp_dir = os.path.dirname(os.path.realpath(ra_pkg.__file__))
        cfg_yaml = os.path.join(resp_dir, "configs", "config.yaml")
        mtype_json = os.path.join(resp_dir, "configs", "mtype_config.json")
        tk2cat_dir = os.path.join(resp_dir, "token2category")

        # 1) 无参构造 + legacy 3 参构造 + yaml 单参构造均可执行双模式
        det_default = ILLDetector()
        det_legacy = ILLDetector(cfg_yaml, mtype_json, tk2cat_dir)
        det_yaml = ILLDetector(cfg_yaml)
        self.assertEqual(det_default.window_size, 128)
        self.assertEqual(det_legacy.window_size, 128)
        self.assertEqual(det_yaml.window_size, 128)

        # 未绑定分词器时，在 detector/run 传入 model_dir 即可动态走 token-only
        self.assertEqual(
            det_legacy.detector([a_id, lone_id], self.model_dir),
            DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8"),
        )
        self.assertEqual(
            det_legacy.run([[a_id] * 200], [self.tok_path]),
            [[True, 3]],
        )

        # 2) 用 model_dir 初始化的实例同样兼容 logprob 调用，且可将逻辑模型名回落至已绑定分词器
        det_bound = ILLDetector(self.model_dir)
        lp_nan = [{1000: float("inf"), 1001: -0.1} for _ in range(10)]
        self.assertEqual(det_bound.detector(lp_nan, [1000] * 10, "Qwen3-30B-A3B").ill_type, 4)
        self.assertEqual(det_bound.detector([a_id, lone_id], "Qwen3-30B-A3B").ill_type, 1)
        # 显式传 [] logprobs 保持 3dba894 语义返回正常；整批传 None 同 3dba894 抛 TypeError
        self.assertEqual(det_bound.detector([], [a_id, lone_id]), DetectionResult())
        self.assertEqual(det_bound.run([[]], [[a_id] * 256], [self.model_dir]), [[False, 0]])
        with self.assertRaises(TypeError):
            det_bound.run(None, [[a_id] * 200], ["Qwen3-30B-A3B"])

        # 3) 绑定分词器 + 显式 config_path 组合初始化
        det_combo = ILLDetector(self.tok_path, config_path=cfg_yaml)
        self.assertEqual(det_combo.window_size, 128)
        self.assertEqual(det_combo.detect([a_id] * 200).ill_type, 3)

        # 4) 无分词器的 legacy 实例显式传入 [] 或 None logprobs 保持 3dba894 空输入语义；省略则报错
        self.assertEqual(det_legacy.detector([], [a_id, lone_id]), DetectionResult())
        self.assertEqual(det_legacy.detector(None, [a_id, lone_id], "Qwen3-30B-A3B"), DetectionResult())
        with self.assertRaises(ValueError):
            det_legacy.detector([a_id, lone_id])

        # 5) 自动识别的 think_end 在构造绑定、首次动态加载、缓存命中三条路径均正确传递至内部检测器
        with tempfile.TemporaryDirectory() as tmp:
            words = [f"tok{i}" for i in range(400)]
            th_spec = _make_bytelevel_spec(extra_pieces=words, special_tokens=("</think>",))
            th_vocab = {**th_spec["model"]["vocab"], **{e["content"]: e["id"] for e in th_spec["added_tokens"]}}
            th_path = os.path.join(tmp, "think_tok.json")
            with open(th_path, "w", encoding="utf-8") as f:
                json.dump(th_spec, f)

            w_ids = [th_vocab[w] for w in words]
            th_id = th_vocab["</think>"]
            # 思考段含 5 份带单字扰动的 150 词草稿（c<=4 不触发），回答段再复述 5 份：
            # 保留 think_end 时边界重置仍保持正常；若丢失 think_end 则在回答段触发 A5_n4_W512
            draft = w_ids[:150]

            def noisy_copies(n_copies, offset):
                out = []
                for k in range(n_copies):
                    c = list(draft)
                    c[(k * 13 + offset) % len(c)] = w_ids[150 + offset + k]
                    out.extend(c)
                return out

            seq_with_think = noisy_copies(5, 0) + [th_id] + noisy_copies(5, 20)
            det_th_bound = ILLDetector(th_path)
            self.assertEqual(det_th_bound.think_end, th_id)
            no_think_rep = RepetitionDetector(det_th_bound.repetition_detector.tables, think_end=None)
            self.assertGreaterEqual(no_think_rep.detect(seq_with_think)[0], 0)
            self.assertEqual(det_th_bound.detect(seq_with_think), DetectionResult())

            det_th_dynamic = ILLDetector()
            self.assertEqual(det_th_dynamic.detector(seq_with_think, th_path), DetectionResult())
            self.assertEqual(len(det_th_dynamic._dynamic_detectors), 1)
            self.assertEqual(det_th_dynamic.detector(seq_with_think, th_path), DetectionResult())

    def test_validation_errors(self):
        det_unbound = ILLDetector()
        with self.assertRaises(ValueError):
            det_unbound.detect([1, 2, 3])
        with self.assertRaises(ValueError):
            analyze_output_anomaly([[1, 2, 3]], "Qwen3-30B-A3B")
        with self.assertRaises(ValueError):
            analyze_output_anomaly([[1, 2, 3]], None)
        with self.assertRaises(FileNotFoundError):
            analyze_output_anomaly([], "/nonexistent/msprobe/tokenizer.json")
        with self.assertRaises(ValueError):
            ILLDetector(None)
        with self.assertRaises(TypeError):
            ILLDetector(think_end=True)

        det_bound = ILLDetector(self.tok_path)
        with self.assertRaises(ValueError):
            det_bound.run([1, 2, 3])
        with self.assertRaises(ValueError):
            det_bound.run([[0, 1], [0, 1]], [self.tok_path, self.tok_path, self.tok_path])
        with self.assertRaises(ValueError):
            det_bound.run([None], [[0, 1], [0, 1]])
        with self.assertRaises(TypeError):
            det_bound.detector([0, 1], tier="invalid")
        with self.assertRaises(TypeError):
            det_bound.run([[0, 1]], tier="invalid")
        with self.assertRaises(ValueError):
            analyze_output_anomaly("123", self.tok_path)

    def test_dynamic_cache_reuse_for_unweakrefable_and_dir_fallback(self):
        from msprobe.response_anomaly import _vocab
        from msprobe.response_anomaly.detector import _DYNAMIC_CACHE_MAX

        class SlottedTokenizer:
            __slots__ = ("tag",)

            def __init__(self, tag="default"):
                self.tag = tag

            @staticmethod
            def get_vocab():
                return {"a": 0, "b": 1}

        _vocab._NONWEAK_OBJ_CACHE.clear()
        tok = SlottedTokenizer()
        det = ILLDetector()
        with patch("msprobe.response_anomaly._vocab._decode_and_build", wraps=_vocab._decode_and_build) as spy_build:
            for _ in range(3):
                self.assertEqual(det.run([[0, 1]], tok), [[False, 0]])
            self.assertEqual(spy_build.call_count, 1)
            self.assertEqual(len(det._dynamic_detectors), 1)

        # Verify bounded LRU eviction when rotating many distinct unweakrefable tokenizers.
        det_lru = ILLDetector()
        for idx in range(_DYNAMIC_CACHE_MAX + 5):
            ephemeral = SlottedTokenizer(tag=f"t{idx}")
            self.assertEqual(det_lru.run([[0, 1]], ephemeral), [[False, 0]])
        self.assertLessEqual(len(det_lru._dynamic_detectors), _DYNAMIC_CACHE_MAX)
        self.assertLessEqual(len(_vocab._NONWEAK_OBJ_CACHE), _vocab._NONWEAK_CACHE_MAX)

        # Directory without tokenizer.json (AutoTokenizer fallback) should hit _BUNDLE_CACHE on repeats.
        with tempfile.TemporaryDirectory() as tmp:
            fallback_dir = os.path.join(tmp, "slow_tok")
            os.makedirs(fallback_dir)
            with open(os.path.join(fallback_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
                json.dump({"added_tokens_decoder": {"1": {"content": "</think>", "special": True}}}, f)

            fake_transformers = types.ModuleType("transformers")
            load_calls = 0

            class CountingAutoTokenizer:
                @staticmethod
                def from_pretrained(path, trust_remote_code=False, local_files_only=False):
                    nonlocal load_calls
                    load_calls += 1
                    return SlottedTokenizer()

            fake_transformers.AutoTokenizer = CountingAutoTokenizer
            det_dir = ILLDetector()
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                for _ in range(3):
                    self.assertEqual(det_dir.run([[0, 1]], fallback_dir), [[False, 0]])
            self.assertEqual(load_calls, 1)
            self.assertEqual(len(det_dir._dynamic_detectors), 1)

    def test_path_bundle_byte_budget_evicts_lru_and_preserves_live_detectors(self):
        from msprobe.response_anomaly import _vocab

        with patch.dict(os.environ, {"MSPROBE_VOCAB_CACHE_MB": "128"}):
            self.assertEqual(_vocab._default_cache_max_bytes(), 128 * 1024 * 1024)
        with patch.dict(os.environ, {"MSPROBE_VOCAB_CACHE_MB": "invalid"}):
            self.assertEqual(_vocab._default_cache_max_bytes(64), 64 * 1024 * 1024)

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            _vocab, "_BUNDLE_CACHE", OrderedDict()
        ), patch.object(_vocab, "_OBJ_CACHE", OrderedDict()), patch.object(
            _vocab, "_NONWEAK_OBJ_CACHE", OrderedDict()
        ):
            paths = [Path(tmp) / f"{name}.json" for name in ("a", "b", "c", "d", "large")]
            spec = Path(self.tok_path).read_text(encoding="utf-8")
            for path in paths[:4]:
                path.write_text(spec, encoding="utf-8")
            paths[4].write_text(json.dumps(_make_bytelevel_spec(extra_pieces=("a" * 4096,))), encoding="utf-8")

            first, second = ILLDetector(paths[0]), ILLDetector(paths[1])
            rt = first.rare_detector.tables
            self.assertEqual((rt["tf"].dtype, rt["lcat_s"].dtype, "cp" in rt), (np.float32, np.int8, False))
            self.assertEqual((len(rt["bytes"][:2]), rt["bytes"][-1]), (2, rt["bytes"][len(rt["bytes"]) - 1]))
            size = _vocab._bundle_size_bytes((rt, first.repetition_detector.tables, first.think_end))
            tokens = [self.vocab["a"], self.vocab[self.be[0x80]]]
            expected = DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8")

            with patch.object(_vocab, "_BUNDLE_CACHE_MAX_BYTES", 2 * size):
                self.assertIs(ILLDetector(paths[0]).rare_detector.tables, first.rare_detector.tables)
                ILLDetector(paths[2])
                self.assertEqual((len(_vocab._BUNDLE_CACHE), second.detect(tokens)), (2, expected))
                rebuilt = ILLDetector(paths[1])
                self.assertIsNot(rebuilt.rare_detector.tables, second.rare_detector.tables)
                self.assertEqual(rebuilt.detect(tokens), expected)
                del first, second, rebuilt
                _vocab._BUNDLE_CACHE.clear()
                gc.collect()

                # 跨多个未绑定 ILLDetector 共享统一进程预算：逐出后旧表立即被 GC 释放，且多线程共享单实例并发切换安全。
                det1, det2, refs = ILLDetector(), ILLDetector(), []
                for det, grp in ((det1, paths[:2]), (det2, paths[2:4])):
                    for p in grp:
                        self.assertEqual(det.detect(tokens, model_config=p), expected)
                        refs.append(weakref.ref(_vocab._get_bundle_cache(next(reversed(_vocab._BUNDLE_CACHE)))[0]))
                gc.collect()
                self.assertEqual([r() is None for r in refs], [True, True, False, False])
                self.assertEqual((len(det1._dynamic_detectors), len(det2._dynamic_detectors)), (0, 2))

                shared = ILLDetector()
                with ThreadPoolExecutor(max_workers=4) as pool:
                    results = list(
                        pool.map(
                            lambda tid: [shared.detect(tokens, model_config=paths[(tid + s) % 4]) for s in range(16)],
                            range(4),
                        )
                    )
                self.assertTrue(all(r == expected for batch in results for r in batch))

            with patch.object(_vocab, "_BUNDLE_CACHE_MAX", 2):
                _vocab._BUNDLE_CACHE.clear()
                ILLDetector(paths[0])
                ILLDetector(paths[1])
                live_tok = types.SimpleNamespace(get_vocab=lambda: {"a": 0})
                ILLDetector(live_tok)
                self.assertLessEqual(
                    len(_vocab._BUNDLE_CACHE) + len(_vocab._OBJ_CACHE) + len(_vocab._NONWEAK_OBJ_CACHE), 2
                )

            with patch.object(_vocab, "_BUNDLE_CACHE_MAX_BYTES", size):
                _vocab._BUNDLE_CACHE.clear()
                hot, large = ILLDetector(paths[0]), ILLDetector(paths[4])
                self.assertEqual(large.detect(tokens), expected)
                self.assertIsNot(ILLDetector(paths[4]).rare_detector.tables, large.rare_detector.tables)
                self.assertIs(ILLDetector(paths[0]).rare_detector.tables, hot.rare_detector.tables)
                self.assertEqual(len(_vocab._BUNDLE_CACHE), 1)

    def test_oversized_mutation_cache_invalidation(self):
        from msprobe.response_anomaly import _vocab

        class SlottedTok:
            __slots__ = ("mergeable_ranks", "_special_tokens")

            def __init__(self, ranks):
                self.mergeable_ranks, self._special_tokens = dict(ranks), {}

        class WeakTok:
            def __init__(self, ranks):
                self.mergeable_ranks, self._special_tokens = dict(ranks), {}

        bad_res = DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8")
        for cls in (SlottedTok, WeakTok):
            with patch.object(_vocab, "_OBJ_CACHE", OrderedDict()), patch.object(
                _vocab, "_NONWEAK_OBJ_CACHE", OrderedDict()
            ):
                tok = cls({b"a": 0})
                probe = ILLDetector(tok)
                bsize = _vocab._bundle_size_bytes((probe.rare_detector.tables, probe.repetition_detector.tables, None))
                del probe
                with patch.object(_vocab, "_BUNDLE_CACHE_MAX_BYTES", bsize + 64):
                    self.assertEqual(ILLDetector(tok).detect([0]), DetectionResult())
                    tok.mergeable_ranks = {b"a": 0, b"b": 1, b"x" * 8192: 2}
                    self.assertEqual(ILLDetector(tok).detect([0]), DetectionResult())
                    tok.mergeable_ranks = {b"\x80": 0}
                    self.assertEqual(ILLDetector(tok).detect([0]), bad_res)

    def test_concurrent_path_bundle_publication(self):
        from msprobe.response_anomaly import _vocab

        barrier = Barrier(2)
        build = _vocab._decode_and_build

        def concurrent_build(*args):
            barrier.wait(timeout=10)
            return build(*args)

        with patch.object(_vocab, "_BUNDLE_CACHE", OrderedDict()), patch.object(
            _vocab, "_decode_and_build", concurrent_build
        ), ThreadPoolExecutor(max_workers=2) as pool:
            first, second = pool.map(ILLDetector, (self.tok_path, self.tok_path))
            self.assertIs(first.rare_detector.tables, second.rare_detector.tables)
            self.assertIs(first.repetition_detector.tables, second.repetition_detector.tables)
            self.assertEqual(len(_vocab._BUNDLE_CACHE), 1)

    def test_legacy_mixed_positional_and_keyword_args(self):
        lp_normal = [{1000: -0.1, 1001: -0.2}]
        lp_nan = [{1000: float("nan"), 1001: -0.1}]
        a_id = self.vocab["a"]
        lone_id = self.vocab[self.be[0x80]]

        self.assertEqual(analyze_output_anomaly([lp_normal], tokens=[[1000]], model_configs=[None]), [[False, 0]])
        self.assertEqual(analyze_output_anomaly([lp_nan], tokens=[[1000]], model_configs=[None]), [[True, 4]])
        self.assertEqual(analyze_output_anomaly([lp_nan], tokens=[[1000]]), [[True, 4]])
        self.assertEqual(
            analyze_output_anomaly([None], tokens=[[a_id, lone_id]], model_configs=[self.model_dir]),
            [[False, 0]],
        )

        det = ILLDetector()
        self.assertEqual(det.run([lp_nan], tokens=[[1000]], model_configs=[None]), [[True, 4]])
        self.assertEqual(det.run([lp_normal], tokens=[[1000]]), [[False, 0]])
        self.assertEqual(det.detector(lp_nan, tokens=[1000], model_config=None), DetectionResult(is_ill=True, ill_type=4))
        self.assertEqual(
            det.detector(None, tokens=[a_id, lone_id], model_config=self.model_dir),
            DetectionResult(),
        )

        with self.assertRaises(TypeError):
            det.detector(lp_normal, [1000], tokens=[1000])
        with self.assertRaises(TypeError):
            det.run([lp_normal], [[1000]], tokens=[[1000]])

    def test_cwd_config_does_not_hijack_and_preserves_legacy_trio(self):
        from msprobe.core.common.exceptions import FileCheckException
        import msprobe.response_anomaly as ra_pkg

        lp_nan = [{1000: float("nan"), 1001: -0.1} for _ in range(10)]
        a_id = self.vocab["a"]
        lone_id = self.vocab[self.be[0x80]]
        resp_dir = os.path.dirname(os.path.realpath(ra_pkg.__file__))
        pkg_cfg_text = Path(resp_dir, "configs", "config.yaml").read_text(encoding="utf-8")
        pkg_mtype_text = Path(resp_dir, "configs", "mtype_config.json").read_text(encoding="utf-8")

        # 1) 工作目录仅含无关 ./configs/config.yaml：不劫持默认配置；显式传缺失路径直接报错；单传 config_path 可复用包内默认
        with tempfile.TemporaryDirectory() as tmp:
            app_cfg_dir = os.path.join(tmp, "configs")
            os.makedirs(app_cfg_dir)
            with open(os.path.join(app_cfg_dir, "config.yaml"), "w", encoding="utf-8") as f:
                f.write("application:\n  name: unrelated-service\n")
            custom_cfg = os.path.join(tmp, "custom.yaml")
            Path(custom_cfg).write_text(pkg_cfg_text.replace("window_size: 128", "window_size: 64"), encoding="utf-8")

            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                self.assertEqual(analyze_output_anomaly([lp_nan], [[1000] * 10], [None]), [[True, 4]])
                self.assertEqual(analyze_output_anomaly([a_id, lone_id], self.model_dir), [[True, 1]])
                det_default = ILLDetector()
                self.assertEqual(det_default.window_size, 128)
                det_bound = ILLDetector(self.model_dir)
                self.assertEqual(det_bound.detector(lp_nan, [1000] * 10, None).ill_type, 4)
                self.assertEqual(det_bound.window_size, 128)
                # 仅显式传入单个路径时，其余未传路径回退包内默认（不被工作目录无关 config.yaml 劫持）
                det_partial = ILLDetector(config_path=custom_cfg)
                self.assertEqual(det_partial.window_size, 64)
                det_mtype_only = ILLDetector(mtype_path=os.path.join(resp_dir, "configs", "mtype_config.json"))
                self.assertEqual(det_mtype_only.window_size, 128)
                # 显式传入不存在的相对路径时直接报错，不做静默替换
                with self.assertRaises((FileCheckException, RuntimeError)):
                    ILLDetector(custom_cfg, "./configs/mtype_config.json", "./token2category/")
            finally:
                os.chdir(old_cwd)

        # 2) 工作目录备齐完整旧三件套（./configs/config.yaml + mtype_config.json + ./token2category/）：
        #    无参 ILLDetector() 读取工作目录配置；部分显式传参时未传项严格回退包内默认（不混用工作目录旧文件）
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "configs"))
            os.makedirs(os.path.join(tmp, "token2category"))
            Path(tmp, "configs", "config.yaml").write_text(
                pkg_cfg_text.replace("window_size: 128", "window_size: 64"),
                encoding="utf-8",
            )
            cwd_mtype = json.loads(pkg_mtype_text)
            cwd_mtype["cwd-sentinel-model"] = {"eos": [1]}
            Path(tmp, "configs", "mtype_config.json").write_text(json.dumps(cwd_mtype), encoding="utf-8")
            custom_96 = os.path.join(tmp, "custom_96.yaml")
            Path(custom_96).write_text(pkg_cfg_text.replace("window_size: 128", "window_size: 96"), encoding="utf-8")
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                det_cwd = ILLDetector()
                self.assertEqual(det_cwd.window_size, 64)
                self.assertIn("cwd-sentinel-model", det_cwd.mtype2token)
                det_partial_trio = ILLDetector(config_path=custom_96)
                self.assertEqual(det_partial_trio.window_size, 96)
                self.assertNotIn("cwd-sentinel-model", det_partial_trio.mtype2token)
                self.assertEqual(
                    os.path.realpath(det_partial_trio.tk2cat_path),
                    os.path.realpath(os.path.join(resp_dir, "token2category")),
                )
                self.assertEqual(analyze_output_anomaly([lp_nan], [[1000] * 10], [None]), [[True, 4]])
                det_bound = ILLDetector(self.model_dir)
                self.assertEqual(det_bound.detector(lp_nan, [1000] * 10, None).ill_type, 4)
                self.assertEqual(det_bound.window_size, 128)
            finally:
                os.chdir(old_cwd)

    def test_mutated_tokenizer_invalidates_object_cache(self):
        class MutableWeakrefTokenizer:
            def __init__(self):
                self._vocab = {"a": 0, "b": 1}
                self.all_special_ids = []

            def get_vocab_size(self):
                return len(self._vocab)

            def to_str(self):
                return json.dumps({
                    "model": {"type": "BPE", "vocab": self._vocab, "merges": []},
                    "added_tokens": [],
                    "decoder": None,
                })

            def add_tokens(self, tokens):
                for tok in tokens:
                    if tok not in self._vocab:
                        self._vocab[tok] = len(self._vocab)

        class MutableSlottedTokenizer:
            __slots__ = ("_vocab", "all_special_ids")

            def __init__(self):
                self._vocab = {"a": 0, "b": 1}
                self.all_special_ids = []

            def get_vocab(self):
                return dict(self._vocab)

            def __len__(self):
                return len(self._vocab)

            def add_tokens(self, tokens):
                for tok in tokens:
                    if tok not in self._vocab:
                        self._vocab[tok] = len(self._vocab)

        for tok in (MutableWeakrefTokenizer(), MutableSlottedTokenizer()):
            det1 = ILLDetector(tok)
            self.assertEqual(det1.vocab_size, 2)
            tok.add_tokens(["c"])
            det2 = ILLDetector(tok)
            self.assertEqual(det2.vocab_size, 3)
            self.assertEqual(det2.detect([0, 1, 2]), DetectionResult())

            unbound = ILLDetector()
            self.assertEqual(unbound.run([[0, 1, 2]], tok), [[False, 0]])
            tok.add_tokens(["d"])
            self.assertEqual(unbound.run([[0, 1, 2, 3]], tok), [[False, 0]])

    def test_causal_fired_at_and_arbitration_invariance(self):
        det = ILLDetector(self.model_dir)
        a_id = self.vocab["a"]
        space_id = self.vocab[self.be[ord(" ")]]
        lone_id = self.vocab[self.be[0x80]]

        # bad_utf8 must remain invariant when normal trailing tokens are appended.
        res_single = det.detect([lone_id])
        res_with_tail = det.detect([lone_id, space_id, a_id])
        self.assertEqual(res_single, DetectionResult(is_ill=True, ill_type=1, fired_at=1, reason="bad_utf8"))
        self.assertEqual(res_with_tail, res_single)

        # Appending a trailing space after a_id * 127 + [lone_id] must not flip ill_type 1 -> 3.
        seq_128 = [a_id] * 127 + [lone_id]
        seq_129 = seq_128 + [space_id]
        self.assertEqual(
            det.detect(seq_128),
            DetectionResult(is_ill=True, ill_type=1, fired_at=128, reason="bad_utf8"),
        )
        self.assertEqual(
            det.detect(seq_129),
            DetectionResult(is_ill=True, ill_type=1, fired_at=128, reason="bad_utf8"),
        )


class TestToolCallExclusionAndWrepNovelty(unittest.TestCase):
    def setUp(self):
        self.be = _byte_encoder()
        self.tmp = tempfile.TemporaryDirectory()
        extra = [f"word{i}" for i in range(260)] + ["----", "wait", "hello", "world", "\u4e2d", "\u9192"]
        spec = _make_bytelevel_spec(
            extra_pieces=["".join(self.be[b] for b in p.encode("utf-8")) for p in extra],
            special_tokens=(),
        )
        nxt = max(spec["model"]["vocab"].values()) + 1
        for tok_str in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
            spec["added_tokens"].append({"id": nxt, "content": tok_str, "special": False})
            nxt += 1
        self.spec = spec
        self.vocab = {**spec["model"]["vocab"], **{e["content"]: e["id"] for e in spec["added_tokens"]}}
        self.model_dir = os.path.join(self.tmp.name, "qwen_like")
        self._write_json("qwen_like/tokenizer.json", spec)

    def tearDown(self):
        self.tmp.cleanup()

    def _id(self, text):
        return self.vocab[text] if text in self.vocab else self.vocab["".join(self.be[b] for b in text.encode("utf-8"))]

    def _write_json(self, rel_path, obj):
        path = os.path.join(self.tmp.name, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        return path

    def test_wrep_w2048_novelty_guard(self):
        from msprobe.response_anomaly._repetition import load_repetition_config

        cfg = load_repetition_config()
        wrep_comps = [
            c for c in cfg["components"]
            if c.get("kind") == "M" and c.get("feat") == "wrep_W2048" and c.get("theta") == 0.99 and c.get("S") == 24
        ]
        self.assertEqual(len(wrep_comps), 1)
        self.assertEqual(wrep_comps[0].get("nov"), {"feat": "N_n4_W512", "max": 0.2})

        pool = np.array([self._id(f"word{i}") for i in range(220)], dtype=np.int64)
        rng = np.random.default_rng(77)
        sat_stream = np.concatenate([pool] + [rng.permutation(pool) for _ in range(25)])
        det = ILLDetector(self.model_dir)
        self.assertEqual(det.detect(sat_stream), DetectionResult())

        # Guarded rule suppresses vocab-saturation FP while still firing on a true circling loop (N_n4_W512 == 0).
        rep_tables = det.repetition_detector.tables
        rep_wrep = RepetitionDetector(rep_tables, think_end=det.think_end, config={"name": "wrep", "components": wrep_comps})
        self.assertEqual(rep_wrep.detect(sat_stream), (-1, ""))
        loop_at, loop_reason = rep_wrep.detect(np.tile(pool, 26))
        self.assertGreaterEqual(loop_at, 0)
        self.assertEqual(loop_reason, "wrep_W2048>=0.99 S24 N_n4_W512<=0.2")

        # Without the novelty guard, bare wrep_W2048>=0.99 S24 false-positives on sat_stream.
        bare_cfg = {"name": "bare", "components": [{k: v for k, v in wrep_comps[0].items() if k != "nov"}]}
        old_at, old_reason = RepetitionDetector(rep_tables, think_end=det.think_end, config=bare_cfg).detect(sat_stream)
        self.assertGreaterEqual(old_at, 0)
        self.assertEqual(old_reason, "wrep_W2048>=0.99 S24")

    def test_tool_call_skip_think_protection_and_single_pass(self):
        from msprobe.response_anomaly._rare_chars import RareCharDetector
        from msprobe.response_anomaly._tool_spans import split_non_tool_segments

        det = ILLDetector(self.model_dir)
        th_s, th_e, tc_s, tc_e = (self._id(t) for t in ("<think>", "</think>", "<tool_call>", "</tool_call>"))
        self.assertEqual(det.tool_call_markers, (((tc_s,), (tc_e,)),))

        lone, w0 = self.vocab[self.be[0x80]], self._id("word0")
        loop = [self._id(f"word{i}") for i in range(40)] * 6
        normal = [self._id(f"word{i}") for i in range(10, 90)]
        pure_tool = [tc_s, lone] + loop + [tc_e]
        wrapped = normal + pure_tool + normal

        # Pure and interleaved tool_call spans skipped; single-pass segmentation verified.
        self.assertEqual(det.detect(pure_tool), DetectionResult())
        self.assertEqual(analyze_output_anomaly(pure_tool, self.model_dir, return_detail=True), [DetectionResult()])
        with patch("msprobe.response_anomaly.detector.split_non_tool_segments", wraps=split_non_tool_segments) as spy:
            self.assertEqual(det.detect(wrapped), DetectionResult())
            self.assertEqual(spy.call_count, 1)

        # Internal opt-out via tool_call_markers=None triggers on raw payload (public API keeps auto-skip internal).
        rare_off = RareCharDetector(det.rare_detector.tables, det.rare_detector.model, think_end=det.think_end, tool_call_markers=None)
        rep_off = RepetitionDetector(det.repetition_detector.tables, think_end=det.think_end, tool_call_markers=None)
        self.assertEqual(rare_off.tool_call_markers, ())
        self.assertEqual(rare_off.detect(pure_tool), (2, "bad_utf8"))
        self.assertGreaterEqual(rep_off.detect([tc_s] + loop + [tc_e])[0], 0)

        # Open <think> protects quoted <tool_call>; literal </think> inside active <tool_call> does not break skipping.
        self.assertEqual(
            det.detect([th_s, w0, tc_s, w0, lone, w0, th_e]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=5, reason="bad_utf8"),
        )
        self.assertTrue(det.detect([th_s, tc_s] + loop + [th_e]).ill_type == 3)
        self.assertEqual(det.detect([th_s, w0, th_e, tc_s, w0, th_e, lone] + loop + [tc_e, w0]), DetectionResult())

    def test_segment_disconnect_seam_and_original_fired_at_causality(self):
        det = ILLDetector(self.model_dir)
        tc_s, tc_e, th_e = (self._id(t) for t in ("<tool_call>", "</tool_call>", "</think>"))
        lone, space = self.vocab[self.be[0x80]], self.vocab[self.be[ord(" ")]]
        c2, a2 = self.vocab[self.be[0xC2]], self.vocab[self.be[0xA2]]
        run_id, w_hello = self._id("----"), self._id("hello")

        # 1) Repetition & rare-char UTF-8 seam disconnect across tool_call (paired C2/A2 check + exact fired_at).
        self.assertEqual(det.detect([run_id] * 70 + [tc_s, w_hello, tc_e] + [run_id] * 70), DetectionResult())
        self.assertTrue(det.detect([run_id] * 140).is_ill)
        self.assertEqual(det.detect([c2, a2]), DetectionResult())
        self.assertEqual(
            det.detect([c2, tc_s, w_hello, tc_e, a2]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=5, reason="bad_utf8"),
        )

        # 2) Exact original 1-based fired_at, strict causality, segment-2 repetition offset, and tie-break arbitration.
        latin_prefix = (
            [self._id(f"word{i % 200}") for i in range(120)]
            + [th_e]
            + [self._id(f"word{i % 200}") for i in range(30)]
            + [w_hello]
        )
        after_bad = latin_prefix + [tc_s, w_hello, w_hello, tc_e, space, lone, space]
        expected_pos = len(latin_prefix) + 6
        res_after = det.detect(after_bad)
        self.assertEqual(res_after, DetectionResult(is_ill=True, ill_type=1, fired_at=expected_pos, reason="bad_utf8"))
        self.assertEqual(det.detect(after_bad[:expected_pos]), res_after)

        loop = [self._id(f"word{i}") for i in range(40)] * 6
        res_rep = det.detect(latin_prefix + [tc_s, w_hello, tc_e] + loop)
        seg2_only = det.repetition_detector.detect(loop)
        self.assertEqual((res_rep.is_ill, res_rep.ill_type, res_rep.fired_at, res_rep.reason), (True, 3, len(latin_prefix) + 3 + seg2_only[0], seg2_only[1]))

        tie_seq = [tc_s, w_hello, tc_e] + [self._id("a")] * 127 + [lone, space]
        self.assertEqual(det.detect(tie_seq), DetectionResult(is_ill=True, ill_type=1, fired_at=131, reason="bad_utf8"))

    def test_multitoken_protocols_fallback_and_validation(self):
        from msprobe.response_anomaly._rare_chars import RareCharDetector
        from msprobe.response_anomaly._tool_spans import detect_tool_call_markers, split_non_tool_segments

        # 1) Kimi-K3 XTML multi-token tokenizer.json
        k3_path = self._write_json(
            "k3.json",
            {
                "model": {
                    "type": "Unigram",
                    "vocab": [
                        ["<|open|>", 0.0], ["<|close|>", 0.0], ["<|sep|>", 0.0],
                        ["tools", 0.0], ["think", 0.0], ["answer", 0.0],
                        ["\u2581hello", -1.0], ["\u2581world", -1.0], ["<0x80>", -5.0],
                    ],
                },
                "added_tokens": [
                    {"id": i, "content": s, "special": False} for i, s in enumerate(("<|open|>", "<|close|>", "<|sep|>"))
                ],
                "decoder": {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                    {"type": "ByteFallback"},
                ]},
            },
        )
        det_k3 = ILLDetector(k3_path)
        self.assertEqual(det_k3.tool_call_markers, (((0, 3, 2), (1, 3, 2)),))
        self.assertEqual(det_k3.detect([0, 5, 2, 6, 7, 0, 3, 2, 8, 1, 3, 2, 6, 7]), DetectionResult())
        self.assertEqual(
            det_k3.detect([0, 4, 2, 0, 3, 2, 8, 6, 1, 4, 2]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=7, reason="bad_utf8"),
        )

        # 2) Paired tool markers & unclosed marker scan-continuation edge cases
        self.assertEqual(detect_tool_call_markers({"[TOOL_CALLS]": 9}), ())
        self.assertEqual(detect_tool_call_markers({"[TOOL_CALLS]": 9, "[/TOOL_CALLS]": 12}), (((9,), (12,)),))
        self.assertEqual(split_non_tool_segments([1, 2, 10, 3, 4], (((10,), (11,)),)), [(0, 5)])
        self.assertEqual(
            split_non_tool_segments([1, 10, 3, 12, 88, 99, 13, 4], (((10,), (11,)), ((12,), (13,)))),
            [(0, 3), (7, 8)],
        )
        self.assertEqual(detect_tool_call_markers({"<|python_tag|>": 10, "<|eom_id|>": 11}), (((10,), (11,)),))
        self.assertEqual(split_non_tool_segments([5, 10, 8, 11, 10, 9, 11, 6], (((10,), (11,)),)), [(0, 1), (7, 8)])
        self.assertEqual(split_non_tool_segments([7, 10, 1, 1, 1, 2, 8], (((10,), (1, 1, 2)),)), [(0, 1), (6, 7)])
        self.assertEqual(
            split_non_tool_segments([99, 10, 20, 88, 10, 21, 7], (((10, 20), (10, 21)),), think_pairs=(((99, 10), (7,)),)),
            [(0, 7)],
        )

        # 3) tokenizer_config.json added_tokens_decoder fallback (in-range preserved, out-of-range skipped safely)
        base_spec = _make_bytelevel_spec(extra_pieces=("hello",), special_tokens=())
        for dirname, (s_id, e_id), expected in (("cfg_in", ("10", "11"), (((10,), (11,)),)), ("cfg_oor", ("9999", "10000"), ())):
            self._write_json(f"{dirname}/tokenizer.json", base_spec)
            self._write_json(
                f"{dirname}/tokenizer_config.json",
                {"added_tokens_decoder": {s_id: {"content": "<tool_call>", "special": False}, e_id: {"content": "</tool_call>", "special": False}}},
            )
            self.assertEqual(ILLDetector(os.path.join(self.tmp.name, dirname)).tool_call_markers, expected)

        # 4) Internal invalid tool_call_markers raises ValueError; RepetitionDetector.from_npz defaults to ().
        det_ref = ILLDetector(self.model_dir)
        max_id = self.spec["added_tokens"][-1]["id"]
        for bad in ("invalid", [([], [1])], [(True, 1)], [(max_id + 100, 1)]):
            with self.assertRaises(ValueError):
                RareCharDetector(det_ref.rare_detector.tables, det_ref.rare_detector.model, tool_call_markers=bad)
        self.assertEqual(RepetitionDetector.from_npz(os.path.join(FIXTURES_DIR, "qwen3.npz"), think_end=151668).tool_call_markers, ())

    def test_deepseek_dsml_v32_v4_v41_merges_encode_fn_tiktoken_and_spm(self):
        from msprobe.response_anomaly._tool_spans import detect_tool_call_markers, split_non_tool_segments

        merges = [
            ["f", "u"], ["fu", "n"], ["fun", "c"], ["func", "t"], ["funct", "i"], ["functi", "o"], ["functio", "n"],
            ["t", "o"], ["to", "o"], ["too", "l"],
            ["_", "c"], ["_c", "a"], ["_ca", "l"], ["_cal", "l"], ["_call", "s"],
            ["\u0120", "c"], ["\u0120c", "a"], ["\u0120ca", "l"], ["\u0120cal", "l"], ["\u0120call", "s"],
        ]
        spec = _make_bytelevel_spec(
            extra_pieces=("hello", "done", "=" * 16) + tuple(a + b for a, b in merges),
            special_tokens=("｜DSML｜", "<dsml:", "</dsml:"),
        )
        spec["model"]["merges"] = merges
        ds_path = self._write_json("dsv4_dsml.json", spec)
        vocab = {**spec["model"]["vocab"], **{e["content"]: e["id"] for e in spec["added_tokens"]}}

        det = ILLDetector(ds_path)
        rep_off = RepetitionDetector(det.repetition_detector.tables, think_end=det.think_end, tool_call_markers=None)
        dsml_id = vocab["｜DSML｜"]
        self.assertEqual(len(det.tool_call_markers), 6)
        self.assertIn(((dsml_id, vocab["tool"], vocab["_calls"]), (dsml_id, vocab["tool"], vocab["_calls"])), det.tool_call_markers)
        self.assertIn(((dsml_id, vocab["\u0120calls"]), (dsml_id, vocab["\u0120calls"])), det.tool_call_markers)

        # Native encode_fn and tiktoken object paths match merges path; SPM space_char avoids literal 'Ġ'.
        tags = {"function_calls": [vocab["function"], vocab["_calls"]], "tool_calls": [vocab["tool"], vocab["_calls"]], " calls": [vocab["\u0120calls"]]}
        prefs = {"｜DSML｜": dsml_id, "<dsml:": vocab["<dsml:"], "</dsml:": vocab["</dsml:"]}
        fake_enc = lambda text: next(([p, *tags[text[len(k):]]] for k, p in prefs.items() if text.startswith(k) and text[len(k):] in tags), [])
        self.assertEqual(detect_tool_call_markers(vocab, encode_fn=fake_enc), det.tool_call_markers)

        class MockTiktokenDSML:
            _mergeable_ranks = {b"hello": 0, b"function": 1, b"tool": 2, b"_calls": 3, b" calls": 4}
            _special_tokens = {"｜DSML｜": 5, "<dsml:": 6, "</dsml:": 7}
            _tags = {"function_calls": [1, 3], "tool_calls": [2, 3], " calls": [4]}

            def encode(self, text, allowed_special="none"):
                if allowed_special != "all":
                    raise ValueError("special token disallowed")
                return next(([p, *self._tags[text[len(k):]]] for k, p in self._special_tokens.items() if text.startswith(k) and text[len(k):] in self._tags), [])

        self.assertEqual(len(ILLDetector(MockTiktokenDSML()).tool_call_markers), 6)

        spm_merges = [["\u2581", "c"], ["\u2581c", "a"], ["\u2581ca", "l"], ["\u2581cal", "l"], ["\u2581call", "s"]]
        spm_vocab = {p: i for i, p in enumerate(list("\u0120\u2581calls") + [a + b for a, b in spm_merges] + ["｜DSML｜"])}
        self.assertEqual(
            detect_tool_call_markers(spm_vocab, merges=spm_merges, space_char="\u2581"),
            (((spm_vocab["｜DSML｜"], spm_vocab["\u2581calls"]), (spm_vocab["｜DSML｜"], spm_vocab["\u2581calls"])),),
        )

        # Overlapping prefix, closed tool calls skipped, & unclosed tool calls checked normally across all 6 DSML markers.
        hello, done, payload = vocab["hello"], vocab["done"], [vocab["=" * 16]] * 40
        for s_seq, e_seq in det.tool_call_markers:
            ov = [0, s_seq[0], *s_seq, 1, 2, *e_seq, 3]
            self.assertEqual(split_non_tool_segments(ov, det.tool_call_markers), [(0, 2), (len(ov) - 1, len(ov))])
            self.assertEqual(det.detect([hello, *s_seq, *payload, *e_seq, done]), DetectionResult())
            self.assertEqual(
                det.detect([hello, *s_seq, *payload]),
                DetectionResult(is_ill=True, ill_type=3, fired_at=1 + len(s_seq) + len(payload), reason="run>=500"),
            )
            at_off, reason_off = rep_off.detect([hello, *s_seq, *payload])
            self.assertGreaterEqual(at_off, 0)
            self.assertEqual(reason_off, "run>=500")

        # Unclosed <tool_call> followed by 24-token loop x 120, broken UTF-8, or a subsequent closed tool_call B.
        det_qw = ILLDetector(self.model_dir)
        tc_s, lone = self._id("<tool_call>"), self.vocab[self.be[0x80]]
        unclosed_loop = [self._id(f"word{i}") for i in range(6)] + [tc_s] + [self._id(f"word{i}") for i in range(24)] * 120
        res_loop = det_qw.detect(unclosed_loop)
        self.assertEqual(res_loop, DetectionResult(is_ill=True, ill_type=3, fired_at=192, reason="vllm[32,2000]x3"))
        self.assertEqual(det_qw.detect(unclosed_loop[: res_loop.fired_at]), res_loop)
        self.assertEqual(
            det_qw.detect([self._id("hello"), tc_s, lone]),
            DetectionResult(is_ill=True, ill_type=1, fired_at=3, reason="bad_utf8"),
        )
        # Unclosed DSML function_calls A followed by a closed DSML tool_calls B still skips B's bad_utf8 & repetition.
        a_open = (dsml_id, vocab["function"], vocab["_calls"])
        b_pair = (dsml_id, vocab["tool"], vocab["_calls"])
        ds_lone = vocab[self.be[0x80]]
        self.assertEqual(det.detect([*a_open, hello, *b_pair, ds_lone, *payload, *b_pair, done]), DetectionResult())

    def test_cross_tool_call_sdup_reflection_circling(self):
        det = ILLDetector(self.model_dir)
        tc_s, tc_e = self._id("<tool_call>"), self._id("</tool_call>")
        wait_id, dot_id, nl_id = self._id("wait"), self._id("."), self._id("\n")
        turns = 240

        # 1) Newline-only batch calls (distinct arguments and <TOOL_REPEAT_MIN identical parallel spawn_agent payloads).
        from msprobe.response_anomaly._repetition import TOOL_REPEAT_MIN

        nl_distinct = [t for i in range(turns) for t in (tc_s, self._id(f"word{i % 250}"), tc_e, nl_id)]
        spawn_payload = [self._id(f"word{j}") for j in range(40)]
        nl_same_spawn = [self._id("hello"), nl_id] + [
            t for _ in range(TOOL_REPEAT_MIN - 1) for t in (tc_s, *spawn_payload, tc_e, nl_id)
        ]
        self.assertEqual(det.detect(nl_distinct), DetectionResult())
        self.assertEqual(det.detect(nl_same_spawn), DetectionResult())

        # 2) Unpunctuated 16-word fixed lead-in (even containing 'wait') drops incomplete fragments at tool boundaries.
        lead16 = [wait_id, *[self._id(f"word{j}") for j in range(15)]]
        unpunct_fixed = [t for i in range(turns) for t in (*lead16, tc_s, self._id(f"word{20 + (i % 230)}"), tc_e)]
        self.assertEqual(det.detect(unpunct_fixed), DetectionResult())

        # 3) Punctuated 16-word operational lead-in without reflection markers is guarded by mark_W1024.
        plain16 = [*[self._id(f"word{j}") for j in range(16)], dot_id]
        punct_plain = [t for i in range(turns) for t in (*plain16, tc_s, self._id(f"word{20 + (i % 230)}"), tc_e)]
        self.assertEqual(det.detect(punct_plain), DetectionResult())

        # 4) Completed reflective sentences (exact and paraphrased) across tool calls fire sdup_N16 with causal fired_at.
        refl_exact = [t for i in range(turns) for t in (*lead16, dot_id, tc_s, self._id(f"word{20 + (i % 230)}"), tc_e)]
        rng = np.random.default_rng(19)
        base14 = np.array([self._id(f"word{j}") for j in range(14)], dtype=np.int64)
        refl_paraphrase = [
            t
            for i in range(turns)
            for t in (
                wait_id,
                *rng.permutation(base14).tolist(),
                self._id(f"word{30 + (i % 200)}"),
                dot_id,
                tc_s,
                self._id(f"word{20 + (i % 230)}"),
                tc_e,
            )
        ]
        for seq in (refl_exact, refl_paraphrase):
            res = det.detect(seq)
            self.assertTrue(res.is_ill)
            self.assertEqual(res.ill_type, 3)
            self.assertTrue(res.reason.startswith("sdup_N16"))
            self.assertEqual(det.detect(seq[: res.fired_at]), res)

    def test_consecutive_identical_tool_call_fallback(self):
        from msprobe.response_anomaly._repetition import RepetitionDetector, TOOL_REPEAT_MIN, _TOOL_REPEAT_MAX_GAP
        from msprobe.response_anomaly._tool_spans import split_non_tool_segments

        det = ILLDetector(self.model_dir)
        tc_s, tc_e, nl_id = self._id("<tool_call>"), self._id("</tool_call>"), self._id("\n")
        hello_id, digit_id, run_id = self._id("hello"), self._id("0"), self._id("----")
        lone_id = self.vocab[self.be[0x80]]
        call_a = [tc_s, *[self._id(f"word{j}") for j in range(12)], tc_e]
        call_b = [tc_s, *[self._id(f"word{j}") for j in range(20, 32)], tc_e]

        # 1) Pure closed tool_call (segs == [], 0-token gap): 31 normal, 32 triggers at exact end_32 with single pass.
        self.assertEqual(det.detect(call_a * (TOOL_REPEAT_MIN - 1)), DetectionResult())
        pure_32 = call_a * TOOL_REPEAT_MIN
        expected_pure = DetectionResult(
            is_ill=True, ill_type=3, fired_at=len(pure_32), reason=f"tool_call_repeat>={TOOL_REPEAT_MIN}"
        )
        with patch("msprobe.response_anomaly.detector.split_non_tool_segments", wraps=split_non_tool_segments) as spy:
            self.assertEqual(det.detect(pure_32), expected_pure)
            self.assertEqual(spy.call_count, 1)
        # Strict causality & trailing-token invariance.
        pure_with_tail = pure_32 + [hello_id, nl_id] + call_b * 5
        self.assertEqual(det.detect(pure_with_tail), expected_pure)
        self.assertEqual(det.detect(pure_with_tail[: expected_pure.fired_at]), expected_pure)

        # 2) Newline-separated calls (N=32 and N=240) fire at exact 32nd call closing coordinate.
        prefix = [hello_id, nl_id]
        nl_240 = prefix + [t for _ in range(240) for t in (*call_a, nl_id)]
        end_32_nl = len(prefix) + (TOOL_REPEAT_MIN - 1) * (len(call_a) + 1) + len(call_a)
        res_nl = det.detect(nl_240)
        self.assertEqual(
            res_nl, DetectionResult(is_ill=True, ill_type=3, fired_at=end_32_nl, reason=f"tool_call_repeat>={TOOL_REPEAT_MIN}")
        )
        self.assertEqual(det.detect(nl_240[: res_nl.fired_at]), res_nl)

        # 3) DeepSeek DSML container repeats leave outer '>\n<' (norm == SEP) in inter-span gaps and still trigger.
        ds_merges = [
            ["f", "u"], ["fu", "n"], ["fun", "c"], ["func", "t"], ["funct", "i"], ["functi", "o"], ["functio", "n"],
            ["_", "c"], ["_c", "a"], ["_ca", "l"], ["_cal", "l"], ["_call", "s"],
        ]
        ds_spec = _make_bytelevel_spec(
            extra_pieces=("hello",) + tuple(a + b for a, b in ds_merges),
            special_tokens=("｜DSML｜", "<tool_response>"),
        )
        ds_spec["model"]["merges"] = ds_merges
        ds_path = self._write_json("dsml_tool_repeat.json", ds_spec)
        ds_vocab = {**ds_spec["model"]["vocab"], **{e["content"]: e["id"] for e in ds_spec["added_tokens"]}}
        det_ds = ILLDetector(ds_path)
        ds_tag = [ds_vocab["｜DSML｜"], ds_vocab["function"], ds_vocab["_calls"]]
        ds_lt, ds_gt, ds_sl, ds_nl = ds_vocab["<"], ds_vocab[">"], ds_vocab["/"], ds_vocab[self.be[ord("\n")]]
        ds_call = [ds_lt, *ds_tag, ds_gt, ds_vocab["hello"], ds_lt, ds_sl, *ds_tag, ds_gt, ds_nl]
        self.assertEqual(det_ds.detect(ds_call * (TOOL_REPEAT_MIN - 1)), DetectionResult())
        ds_32 = ds_call * TOOL_REPEAT_MIN
        res_ds = det_ds.detect(ds_32)
        self.assertEqual(
            res_ds,
            DetectionResult(
                is_ill=True,
                ill_type=3,
                fired_at=len(ds_32) - 2,  # ends right after closing ds_tag, before trailing '>' and '\n'
                reason=f"tool_call_repeat>={TOOL_REPEAT_MIN}",
            ),
        )
        self.assertEqual(det_ds.detect(ds_32[: res_ds.fired_at]), res_ds)
        # Special token (<tool_response>) in gap breaks DSML consecutive streak.
        tr_id = ds_vocab["<tool_response>"]
        self.assertEqual(
            det_ds.detect(ds_call * (TOOL_REPEAT_MIN - 1) + [tr_id] + ds_call * (TOOL_REPEAT_MIN - 1)),
            DetectionResult(),
        )

        # 4) Streak breakers: word, digit, over-limit separator gap (>8), and alternating A/B calls.
        half = call_a * (TOOL_REPEAT_MIN - 1)
        for breaker in ([hello_id], [digit_id], [nl_id] * (_TOOL_REPEAT_MAX_GAP + 1)):
            self.assertEqual(det.detect(half + breaker + half), DetectionResult())
        self.assertEqual(det.detect((call_a + call_b) * 40), DetectionResult())

        # 5) Arbitration with RareCharDetector (bad_utf8) and text repetition (vllm[32,2000]x3), plus RareChar skip isolation.
        self.assertEqual(
            det.detect([hello_id, lone_id, nl_id] + pure_32),
            DetectionResult(is_ill=True, ill_type=1, fired_at=2, reason="bad_utf8"),
        )
        self.assertEqual(
            det.detect(pure_32 + [hello_id, lone_id]),
            expected_pure,
        )
        # bad_utf8 inside closed tool_call remains skipped by RareCharDetector while 32x repeat fires ill_type=3.
        call_with_bad = [tc_s, lone_id, hello_id, tc_e]
        self.assertEqual(
            det.detect(call_with_bad * TOOL_REPEAT_MIN),
            DetectionResult(
                is_ill=True,
                ill_type=3,
                fired_at=len(call_with_bad) * TOOL_REPEAT_MIN,
                reason=f"tool_call_repeat>={TOOL_REPEAT_MIN}",
            ),
        )
        run_seq = [run_id] * 140
        res_text_first = det.detect(run_seq + pure_32)
        self.assertEqual(
            res_text_first,
            DetectionResult(is_ill=True, ill_type=3, fired_at=128, reason="vllm[32,2000]x3"),
        )
        self.assertEqual(det.detect(pure_32 + run_seq), expected_pure)

        # 6) Empty repetition component config keeps detector a no-op.
        rep_empty = RepetitionDetector(det.repetition_detector.tables, think_end=det.think_end, config={"components": []})
        self.assertEqual(rep_empty.detect(pure_32), (-1, ""))


if __name__ == "__main__":
    unittest.main()
