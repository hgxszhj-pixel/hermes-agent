import importlib
import json


provider_module = importlib.import_module("plugins.memory.nowledge-mem.provider")
loader_module = importlib.import_module("plugins.memory")

NowledgeMemProvider = provider_module.NowledgeMemProvider


class FakeClient:
    available = True

    def __init__(self, timeout=30):
        self.timeout = timeout
        self.saved = []

    @staticmethod
    def is_available():
        return FakeClient.available

    def health(self):
        return True

    def working_memory(self):
        return {"content": "Focus: ship plugin quality"}

    def search(self, query="", *, limit=10, filter_labels=None, mode=None):
        return {
            "memories": [
                {
                    "title": "Shipping focus",
                    "content": f"Query was {query}",
                    "labels": ["release"],
                    "score": 0.92,
                }
            ]
        }

    def save(self, content, **kwargs):
        self.saved.append({"content": content, **kwargs})
        return {"id": "mem_123", "content": content}

    def update(self, memory_id, **kwargs):
        return {"memory_id": memory_id, **kwargs}

    def delete(self, memory_id):
        return {"deleted": [memory_id]}

    def delete_many(self, memory_ids):
        return {"deleted": memory_ids}

    def thread_search(self, query="", *, limit=10, source=None):
        return {"threads": [{"id": "thr_1", "query": query, "source": source}]}

    def thread_messages(self, thread_id, *, limit=50, offset=0):
        return {"thread_id": thread_id, "limit": limit, "offset": offset}


def test_load_memory_provider_nowledge_mem(monkeypatch):
    monkeypatch.setattr(provider_module, "NowledgeMemClient", FakeClient)
    provider = loader_module.load_memory_provider("nowledge-mem")
    assert provider is not None
    assert provider.name == "nowledge-mem"
    assert provider.is_available() is True


def test_initialize_and_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(provider_module, "NowledgeMemClient", FakeClient)
    provider = NowledgeMemProvider()
    provider.initialize("session-1", hermes_home=str(tmp_path), platform="cli")

    prompt = provider.system_prompt_block()
    assert "Nowledge Mem" in prompt
    assert "ship plugin quality" in prompt


def test_prefetch_formats_results(monkeypatch, tmp_path):
    monkeypatch.setattr(provider_module, "NowledgeMemClient", FakeClient)
    provider = NowledgeMemProvider()
    provider.initialize("session-1", hermes_home=str(tmp_path), platform="cli")

    result = provider.prefetch("what are we shipping?")
    assert "Recalled from Nowledge Mem" in result
    assert "Shipping focus" in result


def test_handle_tool_call_search(monkeypatch, tmp_path):
    monkeypatch.setattr(provider_module, "NowledgeMemClient", FakeClient)
    provider = NowledgeMemProvider()
    provider.initialize("session-1", hermes_home=str(tmp_path), platform="cli")

    payload = json.loads(provider.handle_tool_call("nmem_search", {"query": "release"}))
    assert payload["memories"][0]["title"] == "Shipping focus"


def test_on_memory_write_mirrors_user_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(provider_module, "NowledgeMemClient", FakeClient)
    provider = NowledgeMemProvider()
    provider.initialize("session-1", hermes_home=str(tmp_path), platform="cli")

    provider.on_memory_write("add", "user", "User prefers concise reviews")
    provider.shutdown()

    assert provider._client.saved[0]["content"] == "User prefers concise reviews"
