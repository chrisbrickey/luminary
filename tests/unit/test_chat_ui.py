"""Unit tests for Streamlit chat UI"""

from unittest.mock import MagicMock, Mock, patch

import pytest

from tests.fake_authors import FAKE_AUTHOR_A, FAKE_AUTHOR_B

from chat_ui import (
    initialize_session_state,
    main,
    initialize_or_rebuild_chain,
)
from src.configs.common import ENGLISH_ISO_CODE, FRENCH_ISO_CODE
from src.schemas import ChatResponse, SourceReference


# --- Test constants ---

# Use centralized fake authors from conftest
DEFAULT_TEST_AUTHOR = FAKE_AUTHOR_A
SECOND_TEST_AUTHOR = FAKE_AUTHOR_B

SOURCES_LABEL_EN = "**References:**"
SOURCES_LABEL_FR = "**Références :**"


# --- Test fixtures ---


class SessionStateMock(dict):
    """Mock for Streamlit session_state that supports both dict and attribute access."""

    def __getattr__(self, key: str) -> object:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'SessionStateMock' object has no attribute '{key}'")

    def __setattr__(self, key: str, value: object) -> None:
        self[key] = value


@pytest.fixture(autouse=True)
def _mock_authors(mock_author_configs):
    """Apply author mocking to all tests in this file."""
    # Also need to patch the chat_ui module since it imports AUTHOR_CONFIGS and DEFAULT_AUTHOR directly
    with patch("chat_ui.AUTHOR_CONFIGS", mock_author_configs), \
         patch("chat_ui.DEFAULT_AUTHOR", DEFAULT_TEST_AUTHOR):
        yield mock_author_configs


# --- Test session state initialization ---


@patch("chat_ui.st")
def test_initialize_session_state_empty(mock_st: Mock) -> None:
    """Test session state initialization when state is empty."""
    mock_st.session_state = SessionStateMock()

    initialize_session_state()

    assert mock_st.session_state["messages"] == []
    assert mock_st.session_state["chain"] is None
    assert mock_st.session_state["current_author"] == DEFAULT_TEST_AUTHOR
    assert mock_st.session_state["show_exit_message"] is None


@patch("chat_ui.st")
def test_initialize_session_state_existing(mock_st: Mock) -> None:
    """Test session state initialization preserves existing values."""
    existing_messages = [{"role": "user", "content": "test"}]
    mock_chain = Mock()

    mock_st.session_state = SessionStateMock(
        {
            "messages": existing_messages,
            "chain": mock_chain,
            "current_author": SECOND_TEST_AUTHOR,
        }
    )

    initialize_session_state()

    # Should not overwrite existing values
    assert mock_st.session_state["messages"] == existing_messages
    assert mock_st.session_state["chain"] == mock_chain
    assert mock_st.session_state["current_author"] == SECOND_TEST_AUTHOR


# --- Test chain rebuilding ---


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_initialize_or_rebuild_chain_first_time(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain is built on first call with default configs."""
    mock_st.session_state = SessionStateMock(
        {
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "messages": [],
        }
    )
    mock_chain = Mock()
    mock_build_chain.return_value = mock_chain

    initialize_or_rebuild_chain(DEFAULT_TEST_AUTHOR)

    mock_check_providers.assert_called_once()
    mock_build_chain.assert_called_once_with(author=DEFAULT_TEST_AUTHOR)
    assert mock_st.session_state["chain"] == mock_chain


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_initialize_or_rebuild_chain_author_changed(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain is rebuilt when author changes."""
    old_chain = Mock()
    mock_st.session_state = SessionStateMock(
        {
            "chain": old_chain,
            "current_author": "voltaire",
            "messages": [{"role": "user", "content": "old message"}],
        }
    )
    new_chain = Mock()
    mock_build_chain.return_value = new_chain

    initialize_or_rebuild_chain(SECOND_TEST_AUTHOR)

    mock_check_providers.assert_called_once()
    mock_build_chain.assert_called_once_with(author=SECOND_TEST_AUTHOR)
    assert mock_st.session_state["chain"] == new_chain
    assert mock_st.session_state["current_author"] == SECOND_TEST_AUTHOR
    # Messages should be cleared when switching authors
    assert mock_st.session_state["messages"] == []


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_initialize_or_rebuild_chain_no_change(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain is not rebuilt when default configs remain unchanged."""
    existing_chain = Mock()
    mock_st.session_state = SessionStateMock(
        {
            "chain": existing_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "messages": [{"role": "user", "content": "existing message"}],
        }
    )

    initialize_or_rebuild_chain(DEFAULT_TEST_AUTHOR)

    # Should not rebuild
    mock_check_providers.assert_not_called()
    mock_build_chain.assert_not_called()
    assert mock_st.session_state["chain"] == existing_chain
    # Messages should be preserved
    assert len(mock_st.session_state["messages"]) == 1


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_rebuild_chain_value_error(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain rebuild handles ValueError from build_chain."""
    mock_st.session_state = SessionStateMock(
        {
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "messages": [],
        }
    )
    mock_st.error = Mock()
    mock_build_chain.side_effect = ValueError("Invalid author")

    initialize_or_rebuild_chain("invalid_author")

    mock_st.error.assert_called_once()
    assert "Configuration error" in mock_st.error.call_args[0][0]
    assert mock_st.session_state["chain"] is None


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_rebuild_chain_runtime_error(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain rebuild handles RuntimeError from check_providers_available."""
    mock_st.session_state = SessionStateMock(
        {
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "messages": [],
        }
    )
    mock_st.error = Mock()
    mock_check_providers.side_effect = RuntimeError("provider not available")

    initialize_or_rebuild_chain(DEFAULT_TEST_AUTHOR)

    mock_st.error.assert_called_once()
    assert "Provider error" in mock_st.error.call_args[0][0]
    assert mock_st.session_state["chain"] is None


@patch("chat_ui.check_providers_available")
@patch("chat_ui.build_chain")
@patch("chat_ui.st")
def test_rebuild_chain_unexpected_error(
    mock_st: Mock, mock_build_chain: Mock, mock_check_providers: Mock
) -> None:
    """Test chain rebuild handles unexpected exceptions."""
    mock_st.session_state = SessionStateMock(
        {
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "messages": [],
        }
    )
    mock_st.error = Mock()
    mock_build_chain.side_effect = Exception("Unexpected error")

    initialize_or_rebuild_chain(DEFAULT_TEST_AUTHOR)

    mock_st.error.assert_called_once()
    assert "Unexpected error" in mock_st.error.call_args[0][0]
    assert mock_st.session_state["chain"] is None


# --- Test main UI ---


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_with_defaults(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test main() uses production default configs."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None  # No user input
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    # Verify initialize_or_rebuild_chain called with default values
    mock_rebuild.assert_called_once_with(DEFAULT_TEST_AUTHOR)

    # Verify available authors come from production config
    selectbox_call = mock_st.selectbox.call_args
    available_authors = selectbox_call[1]["options"]

    # Verify default author is used as initial selection
    author_index = selectbox_call[1]["index"]
    assert available_authors[author_index] == DEFAULT_TEST_AUTHOR


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_renders_title(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main renders the title and caption with correct text."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None  # No user input
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    # Assert on the specific strings visible on page load
    mock_st.title.assert_called_once_with("💡 Luminary")

    # Verify caption calls include the main subtitle
    caption_calls = [call[0][0] for call in mock_st.caption.call_args_list]
    assert "Debate Enlightenment Thinkers" in caption_calls

    # Verify sidebar caption about RAG is shown with exact text
    expected_rag_caption = ("Responses are generated using retrieval-augmented generation (RAG) with historical texts.")
    assert expected_rag_caption in caption_calls

    # Verify chat input placeholder text uses default author
    expected_placeholder = f"Ask {DEFAULT_TEST_AUTHOR.capitalize()} a question in French or English..."
    mock_st.chat_input.assert_called_once_with(expected_placeholder)


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_initializes_session_state(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main calls initialize_session_state."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    mock_init.assert_called_once()


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_sidebar_config(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main renders sidebar configuration."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    # Mock sidebar context manager
    mock_sidebar = MagicMock()
    mock_st.sidebar.__enter__ = Mock(return_value=mock_sidebar)
    mock_st.sidebar.__exit__ = Mock(return_value=False)

    main()

    # Verify selectbox was called (it's called within sidebar context)
    mock_st.selectbox.assert_called_once()


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_rebuilds_chain(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock) -> None:
    """Test that main rebuilds chain with sidebar config."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,
            "current_author": "voltaire",
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = SECOND_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    mock_rebuild.assert_called_once_with(SECOND_TEST_AUTHOR)


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_clear_conversation_button_shows_exit_message(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_author_configs: dict) -> None:
    """Test that Clear conversation button stores exit message in session state for display after rerun."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [{"role": "user", "content": "Previous message"}],
            "chain": Mock(),
            "current_author": SECOND_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = SECOND_TEST_AUTHOR
    mock_st.button.return_value = True  # Trigger "Clear conversation" button
    mock_st.toast = Mock()
    mock_st.rerun = Mock(side_effect=Exception("Rerun called"))  # Prevent actual rerun

    # Run - should raise due to rerun
    try:
        main()
    except Exception as e:
        if str(e) != "Rerun called":
            raise

    # Verify exit message was stored in session state (not displayed immediately)
    assert mock_st.session_state["show_exit_message"] == mock_author_configs[SECOND_TEST_AUTHOR].exit_message

    # Verify messages were cleared
    assert mock_st.session_state["messages"] == []

    # Toast should not be called during button click (it's called after rerun)
    mock_st.toast.assert_not_called()


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_shows_exit_message_toast_after_rerun(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_author_configs: dict) -> None:
    """Test that exit message toast is displayed after rerun when flag is set."""
    exit_message_for_second_author = mock_author_configs[SECOND_TEST_AUTHOR].exit_message
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": Mock(),
            "current_author": SECOND_TEST_AUTHOR,
            "show_exit_message": exit_message_for_second_author,  # Flag set from previous run
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = SECOND_TEST_AUTHOR
    mock_st.button.return_value = False  # Button not clicked this time
    mock_st.toast = Mock()

    main()

    # Verify toast was called with the exit message
    mock_st.toast.assert_called_once_with(exit_message_for_second_author, icon="🪶")

    # Verify flag was cleared after displaying
    assert mock_st.session_state["show_exit_message"] is None


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_displays_existing_messages(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main displays existing messages from session state."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [
                {"role": "user", "content": "Question 1"},
                {
                    "role": "assistant",
                    "content": "Answer 1",
                    "sources": "*References: Source A*",
                },
            ],
            "chain": Mock(),
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False  # Don't trigger "Clear conversation" button

    # Mock chat_message context manager
    mock_chat_message = MagicMock()
    mock_st.chat_message.return_value.__enter__ = Mock(return_value=mock_chat_message)
    mock_st.chat_message.return_value.__exit__ = Mock(return_value=False)

    main()

    # Verify chat_message was called for each message with correct avatars
    assert mock_st.chat_message.call_count == 2

    # First call should be user message with user avatar
    first_call = mock_st.chat_message.call_args_list[0]
    assert first_call[0][0] == "user"
    assert first_call[1]["avatar"] == "👤"

    # Second call should be assistant message with feather avatar
    second_call = mock_st.chat_message.call_args_list[1]
    assert second_call[0][0] == "assistant"
    assert second_call[1]["avatar"] == "🪶"

    # Verify markdown was called for message content
    assert mock_st.markdown.call_count >= 2


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_no_input_returns_early(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main returns early when no input is provided."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": Mock(),
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None  # No input
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    # Chain should not be invoked
    mock_st.session_state["chain"].invoke.assert_not_called()


@patch("chat_ui.detect_language")
@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_processes_user_input(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_detect: Mock
) -> None:
    """Test that main processes user input with language detection."""
    mock_detect.return_value = FRENCH_ISO_CODE
    mock_chain = Mock()
    mock_response = ChatResponse(
        text="Test response",
        retrieved_passage_ids=["id1"],
        retrieved_contexts=["context1"],
        retrieved_source_titles=["Source A"],
        retrieved_sources=[SourceReference(title="Source A")],
        language=FRENCH_ISO_CODE,
    )
    mock_chain.invoke.return_value = mock_response

    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": mock_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = "What is tolerance?"
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    # Mock chat_message and spinner context managers
    mock_chat_message = MagicMock()
    mock_st.chat_message.return_value.__enter__ = Mock(return_value=mock_chat_message)
    mock_st.chat_message.return_value.__exit__ = Mock(return_value=False)

    mock_spinner = MagicMock()
    mock_st.spinner.return_value.__enter__ = Mock(return_value=mock_spinner)
    mock_st.spinner.return_value.__exit__ = Mock(return_value=False)

    main()

    # Verify language was detected
    mock_detect.assert_called_once_with("What is tolerance?")

    # Verify chain was invoked with detected language
    mock_chain.invoke.assert_called_once_with(
        "What is tolerance?", language=FRENCH_ISO_CODE
    )

    # Verify chat_message was called with correct avatars
    assert mock_st.chat_message.call_count == 2

    # First call should be user message with user avatar
    first_call = mock_st.chat_message.call_args_list[0]
    assert first_call[0][0] == "user"
    assert first_call[1]["avatar"] == "👤"

    # Second call should be assistant message with feather avatar
    second_call = mock_st.chat_message.call_args_list[1]
    assert second_call[0][0] == "assistant"
    assert second_call[1]["avatar"] == "🪶"

    # Verify messages were added to session state
    assert len(mock_st.session_state["messages"]) == 2
    assert mock_st.session_state["messages"][0]["role"] == "user"
    assert mock_st.session_state["messages"][0]["content"] == "What is tolerance?"
    assert mock_st.session_state["messages"][1]["role"] == "assistant"
    assert mock_st.session_state["messages"][1]["content"] == "Test response"


@patch("chat_ui.detect_language")
@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_shows_sources_caption(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_detect: Mock
) -> None:
    """Test that main displays sources caption using detected language."""
    mock_detect.return_value = FRENCH_ISO_CODE
    mock_chain = Mock()
    mock_response = ChatResponse(
        text="Test response",
        retrieved_passage_ids=["id1", "id2"],
        retrieved_contexts=["context1", "context2"],
        retrieved_source_titles=["Source A", "Source B"],
        retrieved_sources=[SourceReference(title="Source A"), SourceReference(title="Source B")],
        language=FRENCH_ISO_CODE,
    )
    mock_chain.invoke.return_value = mock_response

    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": mock_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = "Test question"
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    # Mock context managers
    mock_chat_message = MagicMock()
    mock_st.chat_message.return_value.__enter__ = Mock(return_value=mock_chat_message)
    mock_st.chat_message.return_value.__exit__ = Mock(return_value=False)

    mock_spinner = MagicMock()
    mock_st.spinner.return_value.__enter__ = Mock(return_value=mock_spinner)
    mock_st.spinner.return_value.__exit__ = Mock(return_value=False)

    main()

    # Footer renders through st.caption path on first display (same path as replay)
    caption_calls = [call[0][0] for call in mock_st.caption.call_args_list]
    sources_calls = [call for call in caption_calls if SOURCES_LABEL_FR in call]
    assert len(sources_calls) == 1, f"Expected 1 sources caption, got {len(sources_calls)}"

    # Uses detected language to form the label of the references correctly (e.g. french punctuation if fr)
    assert sources_calls[0] == f"{SOURCES_LABEL_FR}\n- Source A\n- Source B"

    # Footer does not use the st.markdown path
    markdown_calls = [call[0][0] for call in mock_st.markdown.call_args_list]
    assert not [call for call in markdown_calls if SOURCES_LABEL_FR in call]


@patch("chat_ui.detect_language")
@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_stores_and_replays_collapsed_sources_footer(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_detect: Mock
) -> None:
    """Test that the collapsed multi-page footer is stored in session state and replayed as a caption."""
    mock_detect.return_value = ENGLISH_ISO_CODE
    mock_chain = Mock()
    mock_response = ChatResponse(
        text="Test response",
        retrieved_passage_ids=["id1", "id2", "id3", "id4"],
        retrieved_contexts=["context1", "context2", "context3", "context4"],
        retrieved_source_titles=[
            "Some Work, page 12",
            "Some Work, page 9",
            "Some Work, page 13",
            "Some Work, page 12",
        ],
        retrieved_sources=[
            SourceReference(title="Some Work", page_number=12),
            SourceReference(title="Some Work", page_number=9),
            SourceReference(title="Some Work", page_number=13),
            SourceReference(title="Some Work", page_number=12),  # duplicate
        ],
        language=ENGLISH_ISO_CODE,
    )
    mock_chain.invoke.return_value = mock_response

    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": mock_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = "Test question"
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    mock_chat_message = MagicMock()
    mock_st.chat_message.return_value.__enter__ = Mock(return_value=mock_chat_message)
    mock_st.chat_message.return_value.__exit__ = Mock(return_value=False)

    mock_spinner = MagicMock()
    mock_st.spinner.return_value.__enter__ = Mock(return_value=mock_spinner)
    mock_st.spinner.return_value.__exit__ = Mock(return_value=False)

    main()

    # Dedup + ascending pages + range collapse: 12, 9, 13, 12 -> "9, 12-13"
    expected_footer = f"{SOURCES_LABEL_EN}\n- Some Work (pages: 9, 12-13)"
    stored_message = mock_st.session_state["messages"][-1]
    assert stored_message["role"] == "assistant"
    assert stored_message["sources"] == expected_footer

    # Replay: a fresh main() call with this message already in history should
    # display the already-collapsed footer via st.caption (chat_ui.py:132-133),
    # not recompute it.
    mock_st.session_state = SessionStateMock(
        {
            "messages": [stored_message],
            "chain": mock_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = None
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False

    main()

    caption_calls = [call[0][0] for call in mock_st.caption.call_args_list]
    assert expected_footer in caption_calls


@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_chain_not_initialized_error(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock
) -> None:
    """Test that main shows error when chain is not initialized."""
    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": None,  # Chain not initialized
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = "Test question"
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False
    mock_st.error = Mock()

    main()

    # Verify error was shown
    mock_st.error.assert_called_once()
    assert "not initialized" in mock_st.error.call_args[0][0]


@patch("chat_ui.detect_language")
@patch("chat_ui.initialize_or_rebuild_chain")
@patch("chat_ui.initialize_session_state")
@patch("chat_ui.st")
def test_main_chain_invocation_error(
    mock_st: Mock, mock_init: Mock, mock_rebuild: Mock, mock_detect: Mock
) -> None:
    """Test that main handles chain invocation errors with localized messages."""
    mock_detect.return_value = ENGLISH_ISO_CODE
    mock_chain = Mock()
    mock_chain.invoke.side_effect = Exception("Chain error")

    mock_st.session_state = SessionStateMock(
        {
            "messages": [],
            "chain": mock_chain,
            "current_author": DEFAULT_TEST_AUTHOR,
            "show_exit_message": None,
        }
    )
    mock_st.chat_input.return_value = "Test question"
    mock_st.selectbox.return_value = DEFAULT_TEST_AUTHOR
    mock_st.button.return_value = False
    mock_st.error = Mock()

    # Mock context managers
    mock_chat_message = MagicMock()
    mock_st.chat_message.return_value.__enter__ = Mock(return_value=mock_chat_message)
    mock_st.chat_message.return_value.__exit__ = Mock(return_value=False)

    mock_spinner = MagicMock()
    mock_st.spinner.return_value.__enter__ = Mock(return_value=mock_spinner)
    mock_st.spinner.return_value.__exit__ = Mock(return_value=False)

    main()

    # Verify language was detected (even though chain fails)
    mock_detect.assert_called_once_with("Test question")

    # Verify error was shown (English localized message)
    mock_st.error.assert_called_once()
    assert "Error generating response" in mock_st.error.call_args[0][0]

    # Verify error message was added to chat history
    assert len(mock_st.session_state["messages"]) == 2
    assert mock_st.session_state["messages"][1]["role"] == "assistant"
    assert "Error generating response" in mock_st.session_state["messages"][1]["content"]
