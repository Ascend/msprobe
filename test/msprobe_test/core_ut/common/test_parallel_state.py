# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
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

import unittest

from msprobe.core.common.exceptions import MsprobeException
from msprobe.core.common.parallel_state import RankGroupGenerator, get_tp_pp_default_groups


class TestRankGroupGenerator(unittest.TestCase):
    def test_order_normalization_and_missing_single_dim(self):
        generator = RankGroupGenerator(
            tensor_parallel=2,
            expert_parallel=1,
            data_parallel=1,
            pipeline_parallel=1,
            context_parallel=1,
            order="TP",
        )

        self.assertEqual(generator.order_with_ep, "tp-pp-dp-ep-cp")
        self.assertEqual(generator.order_without_ep, "tp-pp-dp-cp")
        self.assertEqual(generator.total_size, 2)
        self.assertEqual(generator.size_list_with_ep, [2, 1, 1, 1, 1])
        self.assertEqual(generator.size_list_without_ep, [2, 1, 1, 1])

    def test_ep_not_adjacent_to_dp_then_raise(self):
        with self.assertRaises(MsprobeException) as ctx:
            RankGroupGenerator(2, 2, 2, 1, 1, "ep-tp-dp-pp")
        self.assertEqual(ctx.exception.code, MsprobeException.INVALID_PARAM_ERROR)

    def test_non_single_dim_missing_from_order_then_raise(self):
        with self.assertRaises(MsprobeException) as ctx:
            RankGroupGenerator(2, 1, 1, 1, 1, "dp-pp")
        self.assertEqual(ctx.exception.code, MsprobeException.INVALID_PARAM_ERROR)

    def test_create_mask(self):
        self.assertEqual(RankGroupGenerator.create_mask("tp-dp-pp", "dp"), [False, True, False])
        self.assertEqual(RankGroupGenerator.create_mask("tp-dp-pp", "tp-pp"), [True, False, True])

    def test_create_mask_with_unknown_token_then_raise(self):
        with self.assertRaises(ValueError):
            RankGroupGenerator.create_mask("tp-dp-pp", "cp")

    def test_create_masked_rank_groups(self):
        self.assertEqual(
            RankGroupGenerator.create_masked_rank_groups(4, [2, 2], [True, False]),
            [[0, 1], [2, 3]],
        )
        self.assertEqual(
            RankGroupGenerator.create_masked_rank_groups(4, [2, 2], [False, True]),
            [[0, 2], [1, 3]],
        )

    def test_generate_ranks_for_tp(self):
        generator = RankGroupGenerator(2, 2, 4, 1, 1, "tp-dp-ep-pp")
        self.assertEqual(generator.generate_ranks("tp"), [[0, 1], [2, 3], [4, 5], [6, 7]])

    def test_generate_ranks_for_dp_with_and_without_ep(self):
        generator = RankGroupGenerator(2, 2, 4, 1, 1, "tp-dp-ep-pp")
        self.assertEqual(generator.generate_ranks("dp"), [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertEqual(generator.generate_ranks("dp", separate_ep=True), [[0, 2], [1, 3], [4, 6], [5, 7]])

    def test_generate_all_ranks(self):
        generator = RankGroupGenerator(2, 1, 2, 1, 1, "tp-dp-pp")

        ranks = generator.generate_all_ranks()

        self.assertEqual(ranks["tp"], [[0, 1], [2, 3]])
        self.assertEqual(ranks["dp"], [[0, 2], [1, 3]])
        self.assertEqual(ranks["pp"], [[0], [1], [2], [3]])
        self.assertEqual(ranks["tp_size"], 2)
        self.assertEqual(ranks["dp_size"], 2)
        self.assertEqual(ranks["pp_size"], 1)


class TestGetTpPpDefaultGroups(unittest.TestCase):
    def test_get_default_groups(self):
        tp_groups, pp_groups = get_tp_pp_default_groups(8, tensor_parallel_size=2, pipeline_parallel_size=2)

        self.assertEqual(tp_groups, [[0, 1], [2, 3], [4, 5], [6, 7]])
        self.assertEqual(pp_groups, [[0, 4], [1, 5], [2, 6], [3, 7]])

    def test_world_size_not_divisible_then_raise(self):
        with self.assertRaises(MsprobeException) as ctx:
            get_tp_pp_default_groups(7, tensor_parallel_size=2)
        self.assertEqual(ctx.exception.code, MsprobeException.INVALID_PARAM_ERROR)
