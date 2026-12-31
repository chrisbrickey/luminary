"""Unit tests for scripts/chat.py."""

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from tests.fake_authors import FAKE_AUTHOR_A
from src.configs.authors import DEFAULT_AUTHOR
from src.configs.common import ENGLISH_ISO_CODE, FRENCH_ISO_CODE
from src.i18n import get_message
from src.i18n.keys import SOURCES_LABEL
from src.schemas import ChatResponse, SourceReference

SOURCES_LABEL_EN = get_message(SOURCES_LABEL, ENGLISH_ISO_CODE)

# Use centralized fake author constant from conftest
TEST_AUTHOR = FAKE_AUTHOR_A
TEST_DB_PATH = "data/chroma_db"
TEST_QUESTION = "What progress do you foresee for humanity?"
TEST_RESPONSE_TEXT = "Humanity will advance indefinitely through reason, science, and moral improvement."
TEST_CHUNK_IDS = ["xyz789abc123", "def456ghi789"]
TEST_CONTEXTS = [
    "Context from first chunk about scientific advancement.",
    "Context from second chunk about women's rights.",
]
TEST_SOURCE_TITLE = "Esquisse d'un tableau historique"
TEST_SOURCE_TITLES = [
    f"{TEST_SOURCE_TITLE}, Page 12",
    f"{TEST_SOURCE_TITLE}, Page 9",
    f"{TEST_SOURCE_TITLE}, Page 12",  # duplicate
]
TEST_SOURCE_REFERENCES = [
    SourceReference(title=TEST_SOURCE_TITLE, page_number=12),
    SourceReference(title=TEST_SOURCE_TITLE, page_number=9),
    SourceReference(title=TEST_SOURCE_TITLE, page_number=13),
    SourceReference(title=TEST_SOURCE_TITLE, page_number=12),  # duplicate
]


def create_mock_response(
    text: str = TEST_RESPONSE_TEXT,
    chunk_ids: list[str] | None = None,
    contexts: list[str] | None = None,
    source_titles: list[str] | None = None,
    source_refs: list[SourceReference] | None = None,
    language: str = FRENCH_ISO_CODE,
) -> ChatResponse:
    """Create a mock ChatResponse for testing.

    Args:
        text: Response text
        chunk_ids: List of chunk IDs (None = use defaults)
        contexts: List of retrieved contexts (None = use defaults)
        source_titles: List of source titles (None = use defaults)
        source_refs: List of structured source references (None = use defaults)
        language: Response language

    Returns:
        ChatResponse instance
    """
    return ChatResponse(
        text=text,
        retrieved_passage_ids=TEST_CHUNK_IDS if chunk_ids is None else chunk_ids,
        retrieved_contexts=TEST_CONTEXTS if contexts is None else contexts,
        retrieved_source_titles=TEST_SOURCE_TITLES if source_titles is None else source_titles,
        retrieved_sources=TEST_SOURCE_REFERENCES if source_refs is None else source_refs,
        language=language,
    )



class TestFormatChunksOutput:
    """Test format_chunks_output() helper function."""

    def test_format_with_chunks(self) -> None:
        """Test formatting with retrieved chunks."""
        from scripts.chat import format_chunks_output

        response = create_mock_response()
        result = format_chunks_output(response)

        # Test structure
        assert result.startswith("\nRetrieved chunks:")

        # Test that each chunk ID appears in brackets with its context
        assert f"[{TEST_CHUNK_IDS[0]}]" in result
        assert f"[{TEST_CHUNK_IDS[1]}]" in result
        assert TEST_CONTEXTS[0] in result
        assert TEST_CONTEXTS[1] in result

        # Test ordering: first chunk ID should appear before second chunk ID
        first_chunk_pos = result.index(f"[{TEST_CHUNK_IDS[0]}]")
        second_chunk_pos = result.index(f"[{TEST_CHUNK_IDS[1]}]")
        assert first_chunk_pos < second_chunk_pos

        # Test that context appears after its corresponding ID
        first_context_pos = result.index(TEST_CONTEXTS[0])
        assert first_chunk_pos < first_context_pos

    def test_format_with_no_chunks(self) -> None:
        """Test formatting when no chunks retrieved."""
        from scripts.chat import format_chunks_output

        response = create_mock_response(chunk_ids=[], contexts=[])
        result = format_chunks_output(response)

        assert result == "\nRetrieved chunks: none"


@pytest.fixture(autouse=True)
def _mock_authors(mock_author_configs):
    """Apply author mocking to all tests in this file."""
    # Also need to patch the scripts.chat module since it imports AUTHOR_CONFIGS directly
    with patch("scripts.chat.AUTHOR_CONFIGS", mock_author_configs):
        yield


class TestRunInteractiveChat:
    """Test run_interactive_chat() function."""

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_welcome_text_displays(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that welcome text is displayed correctly."""
        from scripts.chat import run_interactive_chat

        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify welcome text
        assert "Welcome to Luminary!" in captured.out
        assert "You are now chatting with Condorcet." in captured.out
        assert "Type 'quit' or press Ctrl+C to exit." in captured.out

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_user_prompt_is_localized(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        test_db_path: Path,
    ) -> None:
        """Test that user prompt uses localized message from DEFAULT_RESPONSE_LANGUAGE."""
        from scripts.chat import run_interactive_chat

        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify input was called with localized prompt (from DEFAULT_RESPONSE_LANGUAGE)
        mock_input.assert_called_with("You: ")

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_author_prompt_is_capitalized_name(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that author response is prefixed with capitalized author name."""
        from scripts.chat import run_interactive_chat

        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify author name is capitalized and used as prompt
        assert "Condorcet:" in captured.out
        assert TEST_RESPONSE_TEXT in captured.out

    @patch("scripts.chat.detect_language")
    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_basic_question_answer_flow(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        mock_detect: MagicMock,
    ) -> None:
        """Test basic question-answer flow with language detection."""
        from scripts.chat import run_interactive_chat

        # Setup mocks
        mock_provider_check.return_value = None
        mock_detect.return_value = FRENCH_ISO_CODE
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response(language=FRENCH_ISO_CODE)
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify provider check
        mock_provider_check.assert_called_once()

        # Verify chain built with correct params
        mock_build_chain.assert_called_once_with(author=TEST_AUTHOR)

        # Verify language detection was called
        mock_detect.assert_called_once_with(TEST_QUESTION)

        # Verify chain invoked with detected language
        mock_chain.invoke.assert_called_once_with(
            TEST_QUESTION, language=FRENCH_ISO_CODE
        )

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_show_chunks_flag(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that --show-chunks displays retrieved chunks."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run with show_chunks=True
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=True,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify chunks are displayed
        assert "Retrieved chunks:" in captured.out
        assert TEST_CHUNK_IDS[0] in captured.out
        assert TEST_CONTEXTS[0] in captured.out

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_chunks_not_shown_by_default(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that chunks are not shown without --show-chunks flag."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run with show_chunks=False
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify chunks are NOT displayed
        assert "Retrieved chunks:" not in captured.out

    @patch("scripts.chat.detect_language")
    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_chunk_ids_not_in_response_output(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        mock_detect: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that chunk IDs never appear in response text (only in --show-chunks mode)."""
        from scripts.chat import run_interactive_chat


        # Setup mocks with response that should NOT contain chunk IDs
        mock_provider_check.return_value = None
        mock_detect.return_value = ENGLISH_ISO_CODE  # Pins the footer to the English label
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run with show_chunks=False
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify response text is displayed
        assert TEST_RESPONSE_TEXT in captured.out

        # Verify chunk IDs from metadata are NOT in the main output
        # (they should only appear in the --show-chunks section)
        assert SOURCES_LABEL_EN in captured.out, "Footer label missing; the split below would be a no-op"
        lines_before_chunks_section = captured.out.split(SOURCES_LABEL_EN)[0]
        for chunk_id in TEST_CHUNK_IDS:
            assert chunk_id not in lines_before_chunks_section

    @patch("scripts.chat.detect_language")
    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_sources_always_displayed(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        mock_detect: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that sources footer uses detected language for formatting."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_detect.return_value = ENGLISH_ISO_CODE  # Detect English
        mock_chain = MagicMock()
        # Response language matches detected language
        mock_chain.invoke.return_value = create_mock_response(language=ENGLISH_ISO_CODE)
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Capture output
        captured = capsys.readouterr()

        # Verify sources are displayed with English formatting (detected language)
        assert SOURCES_LABEL_EN in captured.out  # English label (from response.language="en")

        # Single collapsed bullet exercises sorting (9 before 12), dedup (12 appears once),
        # and range collapsing (12, 13 -> "12-13") through the real CLI path
        assert f"- {TEST_SOURCE_TITLE} (pages: 9, 12-13)" in captured.out

        # Verify deduplication: the title appears in the sources section only once
        sources_section = captured.out.split(SOURCES_LABEL_EN)[1]
        assert sources_section.count(TEST_SOURCE_TITLE) == 1, "Duplicate source should be collapsed into one bullet"

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_quit_command_exits(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that 'quit' command exits gracefully and displays exit message."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify chain was never invoked
        mock_chain.invoke.assert_not_called()

        # Verify exit message appears in output
        captured = capsys.readouterr()
        assert "Au revoir - Condorcet" in captured.out

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_keyboard_interrupt_exits(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that Ctrl+C (KeyboardInterrupt) exits gracefully and displays exit message."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = KeyboardInterrupt()

        # Run - should not raise
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify chain was never invoked
        mock_chain.invoke.assert_not_called()

        # Verify exit message appears in output
        captured = capsys.readouterr()
        assert "Au revoir - Condorcet" in captured.out

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_eof_error_exits(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that EOFError exits gracefully and displays exit message."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = EOFError()

        # Run - should not raise
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify chain was never invoked
        mock_chain.invoke.assert_not_called()

        # Verify exit message appears in output
        captured = capsys.readouterr()
        assert "Au revoir - Condorcet" in captured.out

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_empty_question_skipped(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        test_db_path: Path,
    ) -> None:
        """Test that empty questions are skipped."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["", "   ", "quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify chain was never invoked for empty questions
        mock_chain.invoke.assert_not_called()

    @patch("scripts.chat.detect_language")
    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_multiple_questions(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        mock_detect: MagicMock,
    ) -> None:
        """Test multiple questions with language detection for each."""
        from scripts.chat import run_interactive_chat

        # Setup mocks
        mock_provider_check.return_value = None
        mock_detect.return_value = ENGLISH_ISO_CODE
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response(language=ENGLISH_ISO_CODE)
        mock_build_chain.return_value = mock_chain

        questions = ["Question 1?", "Question 2?", "Question 3?", "quit"]
        mock_input.side_effect = questions

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify language detection called 3 times (once per question)
        assert mock_detect.call_count == 3

        # Verify chain invoked 3 times (not for quit) with language parameter
        assert mock_chain.invoke.call_count == 3
        mock_chain.invoke.assert_has_calls(
            [
                call("Question 1?", language=ENGLISH_ISO_CODE),
                call("Question 2?", language=ENGLISH_ISO_CODE),
                call("Question 3?", language=ENGLISH_ISO_CODE),
            ]
        )

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_provider_check_called(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        test_db_path: Path,
    ) -> None:
        """Test that provider availability is checked."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["quit"]

        # Run
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify provider check was called
        mock_provider_check.assert_called_once()

    @patch("scripts.chat.check_providers_available")
    def test_provider_unavailable_raises(
        self,
        mock_provider_check: MagicMock,
        test_db_path: Path,
    ) -> None:
        """Test that RuntimeError is raised if a provider is not available."""
        from scripts.chat import run_interactive_chat


        # Setup mock to raise
        mock_provider_check.side_effect = RuntimeError("provider not available")

        # Run - should raise
        with pytest.raises(RuntimeError, match="provider not available"):
            run_interactive_chat(
                author=TEST_AUTHOR,
                show_chunks=False,
                verbose=False,
            )

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_invalid_author_raises(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        test_db_path: Path,
    ) -> None:
        """Test that ValueError is raised for invalid author."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_build_chain.side_effect = ValueError("Unknown author")
        mock_input.side_effect = ["quit"]

        # Run - should raise
        with pytest.raises(ValueError, match="Unknown author"):
            run_interactive_chat(
                author="invalid_author",
                show_chunks=False,
                verbose=False,
            )

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_chain_error_continues_loop(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that errors during chain invocation don't exit loop."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = [
            Exception("Chain error"),
            create_mock_response(),
        ]
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = ["Question 1?", "Question 2?", "quit"]

        # Run - should not raise
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=False,
        )

        # Verify error message logged to stderr
        captured = capsys.readouterr()
        assert "Error: Chain error" in captured.err or "Chain error" in captured.err

        # Verify chain invoked twice (error + success)
        assert mock_chain.invoke.call_count == 2

    @patch("scripts.chat.build_chain")
    @patch("scripts.chat.check_providers_available")
    @patch("builtins.input")
    def test_verbose_flag_enables_debug_logging(
        self,
        mock_input: MagicMock,
        mock_provider_check: MagicMock,
        mock_build_chain: MagicMock,
        capsys: pytest.CaptureFixture[str],
        test_db_path: Path,
    ) -> None:
        """Test that verbose flag enables debug logging."""
        from scripts.chat import run_interactive_chat


        # Setup mocks
        mock_provider_check.return_value = None
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = create_mock_response()
        mock_build_chain.return_value = mock_chain
        mock_input.side_effect = [TEST_QUESTION, "quit"]

        # Run with verbose=True
        run_interactive_chat(
            author=TEST_AUTHOR,
            show_chunks=False,
            verbose=True,
        )

        # Verify debug messages logged to stderr
        captured = capsys.readouterr()
        assert "Verbose logging enabled" in captured.err or "DEBUG" in captured.err
        assert "Invoking chain with question:" in captured.err or "Invoking chain" in captured.err


class TestMain:
    """Test main() function."""

    @patch("scripts.chat.run_interactive_chat")
    def test_default_arguments(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test main() with default arguments."""
        with patch("sys.argv", ["chat.py"]):
            from scripts.chat import main

            main()

        # Verify run_interactive_chat called with defaults
        mock_run.assert_called_once()
        call_args = mock_run.call_args
        assert call_args[1]["author"] == DEFAULT_AUTHOR
        assert call_args[1]["show_chunks"] is False
        assert call_args[1]["verbose"] is False


    @patch("scripts.chat.run_interactive_chat")
    def test_custom_author(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test main() with custom --author."""
        custom_author = "gouges"
        with patch("sys.argv", ["chat.py", "--author", custom_author]):
            from scripts.chat import main

            main()

        # Verify custom author used
        call_args = mock_run.call_args
        assert call_args[1]["author"] == custom_author

    @patch("scripts.chat.run_interactive_chat")
    def test_show_chunks_flag(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test main() with --show-chunks flag."""
        with patch("sys.argv", ["chat.py", "--show-chunks"]):
            from scripts.chat import main

            main()

        # Verify show_chunks=True
        call_args = mock_run.call_args
        assert call_args[1]["show_chunks"] is True

    @patch("scripts.chat.run_interactive_chat")
    def test_verbose_flag(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test main() with --verbose flag."""
        with patch("sys.argv", ["chat.py", "--verbose"]):
            from scripts.chat import main

            main()

        # Verify verbose=True
        call_args = mock_run.call_args
        assert call_args[1]["verbose"] is True

    @patch("scripts.chat.run_interactive_chat")
    def test_all_flags_combined(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test main() with all flags combined."""
        custom_author = "gouges"
        with patch(
            "sys.argv",
            [
                "chat.py",
                "--author",
                custom_author,
                "--show-chunks",
                "--verbose",
            ],
        ):
            from scripts.chat import main

            main()

        # Verify all arguments passed correctly
        call_args = mock_run.call_args
        assert call_args[1]["author"] == custom_author
        assert call_args[1]["show_chunks"] is True
        assert call_args[1]["verbose"] is True

    @patch("scripts.chat.run_interactive_chat")
    def test_exception_exits_with_code_1(
        self,
        mock_run: MagicMock,
    ) -> None:
        """Test that exceptions cause exit with code 1."""
        mock_run.side_effect = RuntimeError("Ollama not running")

        with patch("sys.argv", ["chat.py"]):
            from scripts.chat import main

            with pytest.raises(SystemExit) as exc_info:
                main()

            assert exc_info.value.code == 1
