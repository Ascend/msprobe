# -------------------------------------------------------------------------
#  This file is part of the MindStudio project.
# Copyright (c) 2025 Huawei Technologies Co.,Ltd.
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

from mindspore import mint

from msprobe.core.common.const import Const
from msprobe.mindspore.dump.dump_processor.hook_cell.api_register import (
    _inner_used_api,
    get_api_register,
)

MINT_API_KEY = Const.MS_FRAMEWORK + Const.SEP + Const.MS_API_TYPE_MINT


class TestMindsporeInnerUsedApi(unittest.TestCase):
    def test_mint_abs_is_registered_as_inner_used_api(self):
        # 0维(标量)tensor计算norm时会调用mint.abs，必须登记为内部使用API，
        # 否则该调用会被dump hook拦截，导致内部统计触发额外的dump甚至递归。
        self.assertIn(MINT_API_KEY, _inner_used_api)
        api_module, api_names = _inner_used_api[MINT_API_KEY][0], _inner_used_api[MINT_API_KEY][1:]
        self.assertIs(api_module, mint)
        self.assertIn("abs", api_names)

    def test_mint_abs_can_be_registered_and_restored(self):
        # 走真实的initialize_hook路径，确认mint.abs因同时存在于support_wrap_ops.yaml的mint.ops段，
        # 确实进入内部使用API的原始/包装集合（而非仅静态声明在_inner_used_api中），可被注册并恢复。
        registry = get_api_register(return_new=True)
        registry.initialize_hook(None)
        self.assertIn("abs", registry.inner_used_ori_attr[MINT_API_KEY])
        self.assertIn("abs", registry.inner_used_wrapped_attr[MINT_API_KEY])
        original_abs = registry.inner_used_ori_attr[MINT_API_KEY]["abs"][0][1]
        wrapped_abs = registry.inner_used_wrapped_attr[MINT_API_KEY]["abs"][0][1]
        self.assertIsNot(original_abs, wrapped_abs)
        try:
            registry.register_inner_used_api()
            self.assertIs(mint.abs, wrapped_abs)
        finally:
            registry.restore_inner_used_api()
        self.assertIs(mint.abs, original_abs)
