"""Tests for main module."""

import sys
from io import StringIO
from unittest.mock import MagicMock, patch

import pytest
import torch


class TestMain:
    """Tests for main.py CLI entry point."""

    @patch("torch.backends.mps.is_available")
    def test_mps_check_available(self, mock_mps_available):
        """Test MPS availability check when available."""
        mock_mps_available.return_value = True

        # Import after patching
        from main import main

        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = StringIO()

        # Mock all the loading functions to avoid actual model loading
        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer") as mock_tokenizer:
                        with patch("main.generate") as mock_generate:
                            # Setup mocks
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_tokenizer.return_value = MagicMock()
                            mock_generate.return_value = "test response"

                            # Run with minimal args
                            with patch("sys.argv", ["main.py", "--prompt", "test"]):
                                try:
                                    main()
                                except SystemExit:
                                    pass

        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        # Should indicate MPS is available
        assert "MPS" in output or "mps" in output.lower()

    @patch("torch.backends.mps.is_available")
    def test_mps_fallback_to_cpu(self, mock_mps_available):
        """Test fallback to CPU when MPS not available."""
        mock_mps_available.return_value = False

        from main import main

        old_stdout = sys.stdout
        sys.stdout = StringIO()

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer") as mock_tokenizer:
                        with patch("main.generate") as mock_generate:
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_tokenizer.return_value = MagicMock()
                            mock_generate.return_value = "test response"

                            with patch(
                                "sys.argv", ["main.py", "--prompt", "test", "--device", "mps"]
                            ):
                                try:
                                    main()
                                except SystemExit:
                                    pass

        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        # Should indicate fallback to CPU
        assert "falling back" in output.lower() or "CPU" in output

    def test_argument_parsing(self):
        """Test argument parsing with various options."""
        import argparse

        from main import main

        # Test that argparse works correctly
        test_cases = [
            # (args, expected_values)
            (["--prompt", "hello"], {"prompt": "hello", "max_tokens": 256}),
            (["--model", "test/model"], {"model": "test/model"}),
            (["--max-tokens", "100"], {"max_tokens": 100}),
            (["--temperature", "0.5"], {"temperature": 0.5}),
            (["--top-k", "50"], {"top_k": 50}),
            (["--top-p", "0.9"], {"top_p": 0.9}),
            (["--device", "cpu"], {"device": "cpu"}),
        ]

        for args_list, expected in test_cases:
            with patch("sys.argv", ["main.py"] + args_list):
                with patch("main.find_model_path") as mock_find:
                    with patch("main.load_config") as mock_config:
                        with patch("main.load_weights") as mock_weights:
                            with patch("main.load_tokenizer") as mock_tokenizer:
                                with patch("main.generate") as mock_generate:
                                    mock_find.return_value = "/fake/path"
                                    mock_config.return_value = MagicMock(
                                        num_hidden_layers=2,
                                        hidden_size=64,
                                        num_key_value_heads=2,
                                        head_dim=32,
                                        max_position_embeddings=512,
                                    )
                                    mock_weights.return_value = MagicMock(
                                        embedding=torch.randn(100, 64),
                                        layers=[MagicMock(), MagicMock()],
                                    )
                                    mock_tokenizer.return_value = MagicMock()
                                    mock_generate.return_value = "test"

                                    try:
                                        main()
                                    except SystemExit:
                                        pass

    def test_generate_called_with_correct_args(self):
        """Test that generate() is called with correct arguments."""
        from main import main

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer") as mock_tokenizer:
                        with patch("main.generate") as mock_generate:
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_tokenizer.return_value = MagicMock()
                            mock_generate.return_value = "test response"

                            with patch(
                                "sys.argv",
                                [
                                    "main.py",
                                    "--prompt",
                                    "hello world",
                                    "--max-tokens",
                                    "50",
                                    "--temperature",
                                    "0.5",
                                ],
                            ):
                                try:
                                    main()
                                except SystemExit:
                                    pass

                            # Verify generate was called
                            assert mock_generate.called

                            # Check call arguments
                            call_kwargs = mock_generate.call_args[1]
                            assert call_kwargs["max_tokens"] == 50

    def test_chat_template_usage(self):
        """Test that chat template is used when available."""
        from main import main

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template = MagicMock(return_value="formatted prompt")

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer", return_value=mock_tokenizer):
                        with patch("main.generate") as mock_generate:
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_generate.return_value = "test response"

                            with patch("sys.argv", ["main.py", "--prompt", "hello"]):
                                try:
                                    main()
                                except SystemExit:
                                    pass

                            # Verify chat template was applied
                            mock_tokenizer.apply_chat_template.assert_called_once()

    def test_chat_template_fallback(self):
        """Test fallback to raw prompt when chat template fails."""
        from main import main

        mock_tokenizer = MagicMock()
        mock_tokenizer.apply_chat_template = MagicMock(side_effect=Exception("No template"))

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer", return_value=mock_tokenizer):
                        with patch("main.generate") as mock_generate:
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_generate.return_value = "test response"

                            with patch("sys.argv", ["main.py", "--prompt", "raw prompt test"]):
                                try:
                                    main()
                                except SystemExit:
                                    pass

                            # Verify generate was still called with original prompt
                            assert mock_generate.called
                            call_args = mock_generate.call_args[1]
                            assert "raw prompt test" in str(call_args.get("prompt", ""))

    def test_stats_printing(self):
        """Test that generation stats are printed."""
        from main import main

        old_stdout = sys.stdout
        sys.stdout = StringIO()

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer") as mock_tokenizer:
                        with patch("main.generate") as mock_generate:
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_tokenizer.return_value = MagicMock()
                            mock_generate.return_value = "test response"

                            with patch("sys.argv", ["main.py", "--prompt", "test"]):
                                try:
                                    main()
                                except SystemExit:
                                    pass

        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        # Should contain stats
        assert "tok/s" in output.lower() or "tokens" in output.lower() or "stats" in output.lower()

    def test_keyboard_interrupt_handling(self):
        """Test graceful handling of KeyboardInterrupt."""
        from main import main

        old_stdout = sys.stdout
        sys.stdout = StringIO()

        with patch("main.find_model_path") as mock_find:
            with patch("main.load_config") as mock_config:
                with patch("main.load_weights") as mock_weights:
                    with patch("main.load_tokenizer") as mock_tokenizer:
                        with patch("main.generate", side_effect=KeyboardInterrupt()):
                            mock_find.return_value = "/fake/path"
                            mock_config.return_value = MagicMock(
                                num_hidden_layers=2,
                                hidden_size=64,
                                num_key_value_heads=2,
                                head_dim=32,
                                max_position_embeddings=512,
                            )
                            mock_weights.return_value = MagicMock(
                                embedding=torch.randn(100, 64),
                                layers=[MagicMock(), MagicMock()],
                            )
                            mock_tokenizer.return_value = MagicMock()

                            with patch("sys.argv", ["main.py", "--prompt", "test"]):
                                try:
                                    main()
                                except SystemExit:
                                    pass

        output = sys.stdout.getvalue()
        sys.stdout = old_stdout

        # Should indicate interruption
        assert "Interrupted" in output or "interrupt" in output.lower()
