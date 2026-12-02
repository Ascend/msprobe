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

import sys

from msprobe.core.common.log import logger

_registered = False


def _ascend_config_initialized() -> bool:
    module = sys.modules.get("vllm_ascend.ascend_config")
    return module is not None and getattr(module, "_ASCEND_CONFIG", None) is not None


def register() -> None:
    global _registered
    if _registered:
        return
    _registered = True
    from msprobe.kv_monitor.hooks.installer import INSTALLER

    if not _ascend_config_initialized():
        INSTALLER.install()
        logger.debug("[msprobe.kv_monitor] hooks installed via vllm general_plugins entry point")
