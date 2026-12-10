import sys
import unittest
from unittest.mock import patch
from src import client

class ClientTests(unittest.TestCase):
    def test_blank_input_keeps_chat_open(self):
        with patch.object(client, "ProviderManager") as factory:
            manager = factory.return_value
            manager.resolve_endpoint.return_value = ("kaggle", {})
            manager.status.return_value = {"providers": {}}
            manager.chat_completion.return_value = ("kaggle", "hi")
            with patch("builtins.input", side_effect=["", "   ", "hello", "quit"]), patch.object(sys, "argv", ["cloud-llm-chat"]):
                self.assertEqual(client.main(), 0)
            manager.chat_completion.assert_called_once()
            self.assertEqual(manager.chat_completion.call_args.args[0][0], {"role": "user", "content": "hello"})

if __name__ == "__main__":
    unittest.main()
