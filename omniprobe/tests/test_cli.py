# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for the Omniprobe CLI argument parsing."""

from omniprobe_ik.cli.main import create_parser


class TestCLIParser:
    """Test CLI argument parser structure."""

    def test_memory_subcommand(self):
        parser = create_parser()
        args = parser.parse_args(["memory", "./app"])
        assert args.command == "memory"
        assert args.target == "./app"
        assert args.kernel is None
        assert args.dispatches == "all"
        assert args.output is None

    def test_basic_blocks_subcommand(self):
        parser = create_parser()
        args = parser.parse_args(["basic-blocks", "./app"])
        assert args.command == "basic-blocks"
        assert args.target == "./app"

    def test_kernel_filter(self):
        parser = create_parser()
        args = parser.parse_args(["memory", "--kernel", "matmul.*", "./app"])
        assert args.kernel == "matmul.*"

    def test_dispatches(self):
        """Omniprobe dbb53ed's -d grammar passes through unchanged (validated by Omniprobe)."""
        parser = create_parser()
        for spec in ("all", "1", "2,5", "1-10", "10-", "1,3,4:3:100", "1::100"):
            args = parser.parse_args(["memory", "--dispatches", spec, "./app"])
            assert args.dispatches == spec

    def test_malformed_dispatches_exit_2(self, monkeypatch, capsys):
        """Omniprobe's DispatchSpecError (a ValueError) is a usage error: exit 2, message shown."""
        import omniprobe_ik.cli.main as cli

        def bad(args):
            raise ValueError("invalid dispatch spec '2,x': expected a number")

        monkeypatch.setattr(cli, "memory_command", bad)
        monkeypatch.setattr(cli.sys, "argv", ["omniprobe-ik", "memory", "-d", "2,x", "./app"])
        assert cli.main() == 2
        assert "invalid dispatch spec '2,x'" in capsys.readouterr().err

    def test_output_flag(self):
        parser = create_parser()
        args = parser.parse_args(["memory", "-o", "out.json", "./app"])
        assert args.output == "out.json"

    def test_flags_subcommand(self):
        parser = create_parser()
        args = parser.parse_args(["flags", "basic-blocks", "--offload-arch", "gfx942"])
        assert args.command == "flags"
        assert args.analysis == "basic-blocks"
        assert args.offload_arch == "gfx942"

    def test_application_arguments_follow_the_target(self):
        from omniprobe_ik.cli.main import _command

        parser = create_parser()
        args = parser.parse_args(
            ["memory", "--kernel", "my_kernel", "--output", "x.json", "./app", "input.dat"]
        )
        assert args.kernel == "my_kernel" and args.output == "x.json"
        assert _command(args) == "./app input.dat"

    def test_double_dash_passes_options_to_the_application(self):
        from omniprobe_ik.cli.main import _command

        args = create_parser().parse_args(["memory", "-k", "k", "--", "./app", "--size", "1024"])
        assert args.kernel == "k"
        assert _command(args) == "./app --size 1024"

    def test_application_double_dash_is_kept(self):
        """argparse consumes the wrapper's separator (before or right after the target);
        a later -- belongs to the application."""
        from omniprobe_ik.cli.main import _command

        parser = create_parser()
        cases = {
            ("memory", "./app", "input.dat", "--", "-x"): "./app input.dat -- -x",
            ("memory", "-k", "k", "./app", "--", "--size", "1"): "./app --size 1",
            ("memory", "--", "./app", "--", "-x"): "./app -- -x",
            ("run", "Heatmap", "--", "./app", "a", "--", "b"): "./app a -- b",
        }
        for argv, command in cases.items():
            assert _command(parser.parse_args(list(argv))) == command, argv

    def test_quoted_command_still_works(self):
        from omniprobe_ik.cli.main import _command

        args = create_parser().parse_args(["basic-blocks", "./app input.dat"])
        assert _command(args) == "./app input.dat"


def _memory_result():
    from omniprobe_ik.api import KernelMemoryResult, MemoryAccess, MemoryAnalysisResult

    access = MemoryAccess("k.hip", 12, 5, 30, 0, "global", "read", 10, 10, 40)
    return MemoryAnalysisResult(
        kernels=[KernelMemoryResult("k", 1, [access], kernel_dispatch=1)],
        uninstrumented_kernels=["other"],
        omniprobe_messages=["omniprobe: WARNING: something"],
    )


def _bb_result():
    from omniprobe_ik.api import BasicBlock, BasicBlockResult, KernelBBResult

    return BasicBlockResult(
        kernels=[KernelBBResult("k", 1, [BasicBlock(0, "k.hip", 3, 1, 8, 512)], kernel_dispatch=1)],
        uninstrumented_kernels=["other"],
        omniprobe_messages=["omniprobe: WARNING: something"],
    )


class _FakeOmniprobe:
    def analyze_memory(self, **kwargs):
        return _memory_result()

    def analyze_basic_blocks(self, **kwargs):
        return _bb_result()


class TestOutputFile:
    """--output writes JSON: the structure the MCP tool of the same name returns."""

    def _run(self, monkeypatch, tmp_path, command):
        import json

        import omniprobe_ik
        import omniprobe_ik.cli.main as cli
        import omniprobe_ik.mcp.server as server

        monkeypatch.setattr(omniprobe_ik, "Omniprobe", _FakeOmniprobe)
        monkeypatch.setattr(server, "Omniprobe", _FakeOmniprobe)
        out = tmp_path / "results.json"
        monkeypatch.setattr(cli.sys, "argv", ["omniprobe-ik", command, "-o", str(out), "./app"])
        assert cli.main() == 0
        return json.loads(out.read_text()), server

    def test_memory_output_is_the_mcp_json(self, monkeypatch, tmp_path):
        written, server = self._run(monkeypatch, tmp_path, "memory")
        assert written == server.analyze_memory("./app")
        assert written["summary"]["global_sites"][0]["line"] == 12

    def test_basic_blocks_output_is_the_mcp_json(self, monkeypatch, tmp_path):
        written, server = self._run(monkeypatch, tmp_path, "basic-blocks")
        assert written == server.analyze_basic_blocks("./app")
        assert written["warnings"] and written["kernels"][0]["basic_blocks"][0]["wave_visits"] == 8

    def test_terminal_output_stays_text(self, monkeypatch, capsys):
        import omniprobe_ik
        import omniprobe_ik.cli.main as cli

        monkeypatch.setattr(omniprobe_ik, "Omniprobe", _FakeOmniprobe)
        monkeypatch.setattr(cli.sys, "argv", ["omniprobe-ik", "memory", "./app"])
        assert cli.main() == 0
        assert "Top sites (worst first)" in capsys.readouterr().out


class TestRunMessages:
    """run forwards Omniprobe's own warnings, without repeating the uninstrumented one."""

    DROPPED = (
        "omniprobe: WARNING: PythonHandler: dispatches were still being processed 60 s after "
        "the Python host began to exit; their reports are dropped"
    )
    SUMMARY = (
        "omniprobe: WARNING: 2 kernel(s) ran uninstrumented because no instrumented clone was "
        "found; they are missing from the analysis:\n  other (1 dispatch)\n"
        "  __amd_rocclr_copyBuffer (1 dispatch)"
    )

    def test_omniprobe_messages_reach_stderr(self, monkeypatch, capsys):
        import omniprobe_ik
        import omniprobe_ik.cli.main as cli
        from omniprobe_ik.raw import AnalyzerRun

        run = AnalyzerRun(
            "handler.py",
            "./app",
            0,
            "report\n",
            "",
            uninstrumented_kernels=["other"],
            omniprobe_messages=[self.DROPPED, self.SUMMARY],
        )
        monkeypatch.setattr(omniprobe_ik, "run_analyzer", lambda *a, **kw: run)
        monkeypatch.setattr(cli.sys, "argv", ["omniprobe-ik", "run", "handler.py", "./app"])
        assert cli.main() == 0
        captured = capsys.readouterr()
        assert captured.err.count(self.DROPPED) == 1
        assert captured.err.count("ran WITHOUT instrumentation") == 1
        assert "__amd_rocclr_copyBuffer" not in captured.err
        assert captured.out == "report\n\n"


class TestTextOutputMessages:
    """memory and basic-blocks show Omniprobe's own warnings in their warnings block,
    without repeating the uninstrumented one; JSON output is unchanged."""

    def _text(self, monkeypatch, capsys, command, result):
        import omniprobe_ik
        import omniprobe_ik.cli.main as cli

        class Fake:
            def analyze_memory(self, **kwargs):
                return result

            def analyze_basic_blocks(self, **kwargs):
                return result

        monkeypatch.setattr(omniprobe_ik, "Omniprobe", Fake)
        monkeypatch.setattr(cli.sys, "argv", ["omniprobe-ik", command, "./app"])
        assert cli.main() == 0
        return capsys.readouterr().out

    def test_memory_and_basic_blocks_show_omniprobe_messages(self, monkeypatch, capsys):
        for command, make in (("memory", _memory_result), ("basic-blocks", _bb_result)):
            result = make()
            result.omniprobe_messages = [TestRunMessages.DROPPED, TestRunMessages.SUMMARY]
            out = self._text(monkeypatch, capsys, command, result)
            assert out.count(TestRunMessages.DROPPED) == 1, command
            assert out.count("ran WITHOUT instrumentation") == 1, command
            assert "__amd_rocclr_copyBuffer" not in out, command
            assert out.index(TestRunMessages.DROPPED) < out.index("Kernel: k"), command

    def test_message_alone_keeps_the_none_line(self, monkeypatch, capsys):
        from omniprobe_ik.api import MemoryAnalysisResult

        result = MemoryAnalysisResult(omniprobe_messages=[TestRunMessages.DROPPED])
        out = self._text(monkeypatch, capsys, "memory", result)
        assert TestRunMessages.DROPPED in out and "  none: no excess cache lines" in out
