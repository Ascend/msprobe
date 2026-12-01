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

import os
import unittest
from unittest.mock import patch

import msprobe.core.common.global_lock as global_lock_module


class FakeSharedMemory:
    def __init__(self, value=0):
        self.buf = [value]
        self.closed = False
        self.unlinked = False

    def close(self):
        self.closed = True

    def unlink(self):
        self.unlinked = True


class TestGlobalLockModule(unittest.TestCase):
    def test_is_main_process(self):
        self.assertTrue(global_lock_module.is_main_process())

    def test_get_lock_name_in_main_process(self):
        self.assertEqual(
            global_lock_module.GlobalLock.get_lock_name(), f"global_lock_{os.getpid()}"
        )

    def test_get_lock_name_in_child_process(self):
        with patch.object(global_lock_module, "is_main_process", return_value=False):
            self.assertEqual(
                global_lock_module.GlobalLock.get_lock_name(), f"global_lock_{os.getppid()}"
            )

    def test_module_level_lock_is_created(self):
        self.assertIsInstance(global_lock_module.global_lock, global_lock_module.GlobalLock)
        self.assertTrue(global_lock_module.GlobalLock.is_lock_exist())


class TestGlobalLock(unittest.TestCase):
    def setUp(self):
        self.lock = global_lock_module.GlobalLock()
        self.lock.release()

    def test_acquire_and_release(self):
        self.assertEqual(self.lock._shm.buf[0], 0)

        self.lock.acquire()
        self.assertEqual(self.lock._shm.buf[0], 1)

        self.lock.release()
        self.assertEqual(self.lock._shm.buf[0], 0)

    def test_acquire_timeout_keeps_lock(self):
        self.lock._shm.buf[0] = 1

        self.lock.acquire(timeout=0)

        self.assertEqual(self.lock._shm.buf[0], 1)

    def test_acquire_spins_when_lock_is_held(self):
        lock = global_lock_module.GlobalLock.__new__(global_lock_module.GlobalLock)
        lock.name = "global_lock_test"
        lock._shm = FakeSharedMemory(value=1)

        with patch.object(global_lock_module.time, "time", side_effect=[0.0, 0.0, 0.2]), \
                patch.object(global_lock_module.time, "sleep", return_value=None) as mock_sleep:
            lock.acquire(timeout=0.1)

        mock_sleep.assert_called_once()
        self.assertEqual(lock._shm.buf[0], 1)

    def test_init_retries_when_lock_is_created_concurrently(self):
        calls = []

        def fake_shared_memory(create, name, size=None):
            calls.append(create)
            if len(calls) == 1:
                raise FileNotFoundError
            if len(calls) == 2:
                raise FileExistsError
            return FakeSharedMemory()

        with patch.object(global_lock_module, "SharedMemory", side_effect=fake_shared_memory), \
                patch.object(global_lock_module.time, "sleep", return_value=None):
            lock = global_lock_module.GlobalLock()

        self.assertEqual(calls, [False, True, False])
        self.assertEqual(lock._shm.buf[0], 0)

    def test_cleanup_unlinks_lock_in_main_process(self):
        lock = global_lock_module.GlobalLock.__new__(global_lock_module.GlobalLock)
        lock.name = "global_lock_test"
        lock._shm = FakeSharedMemory()

        with patch.object(global_lock_module, "is_main_process", return_value=True):
            lock.cleanup()

        self.assertTrue(lock._shm.closed)
        self.assertTrue(lock._shm.unlinked)

    def test_cleanup_does_not_unlink_in_child_process(self):
        lock = global_lock_module.GlobalLock.__new__(global_lock_module.GlobalLock)
        lock.name = "global_lock_test"
        lock._shm = FakeSharedMemory()

        with patch.object(global_lock_module, "is_main_process", return_value=False):
            lock.cleanup()

        self.assertTrue(lock._shm.closed)
        self.assertFalse(lock._shm.unlinked)

    def test_cleanup_when_lock_already_unlinked(self):
        class UnlinkedSharedMemory(FakeSharedMemory):
            def unlink(self):
                raise FileNotFoundError

        lock = global_lock_module.GlobalLock.__new__(global_lock_module.GlobalLock)
        lock.name = "global_lock_test"
        lock._shm = UnlinkedSharedMemory()

        with patch.object(global_lock_module, "is_main_process", return_value=True):
            lock.cleanup()

        self.assertTrue(lock._shm.closed)

    def test_is_lock_exist(self):
        class FakeHandle:
            def close(self):
                pass

        with patch.object(
            global_lock_module, "SharedMemory", side_effect=[FakeHandle(), FileNotFoundError]
        ):
            self.assertTrue(global_lock_module.GlobalLock.is_lock_exist())
            self.assertFalse(global_lock_module.GlobalLock.is_lock_exist())
