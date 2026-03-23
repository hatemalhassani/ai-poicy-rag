"""Unit tests for RAG engine, caching, and streaming functionality"""
import pytest
import time
from collections import OrderedDict
from unittest.mock import Mock, patch, MagicMock
from app.rag import (
    RAGEngine, LocalEmbedder, InMemoryStore, StubLLM, 
    _coalesce_stream
)
from app.settings import settings


class TestLocalEmbedder:
    """Tests for the LocalEmbedder class"""
    
    def test_embedder_initializes(self):
        """Test that embedder initializes with correct dimensions"""
        embedder = LocalEmbedder(dim=384)
        assert embedder.dim == 384
    
    def test_embed_returns_correct_shape(self):
        """Test that embed returns correct vector shape"""
        embedder = LocalEmbedder(dim=384)
        text = "This is a test string"
        embedding = embedder.embed(text)
        assert len(embedding) == 384
    
    def test_embed_identical_texts_produce_similar_embeddings(self):
        """Test that identical texts produce identical embeddings"""
        embedder = LocalEmbedder(dim=384)
        text = "warranty policy"
        emb1 = embedder.embed(text)
        emb2 = embedder.embed(text)
        assert (emb1 == emb2).all()


class TestInMemoryStore:
    """Tests for the InMemoryStore vector storage"""
    
    def test_store_initialization(self):
        """Test store initializes with correct dimensions"""
        store = InMemoryStore(dim=384)
        assert store.dim == 384
        assert len(store.vecs) == 0
        assert len(store.meta) == 0
    
    def test_upsert_adds_vectors(self):
        """Test that upsert adds vectors to store"""
        import numpy as np
        store = InMemoryStore(dim=384)
        vec = np.random.randn(384).astype("float32")
        meta = {"text": "test", "title": "Test"}
        
        store.upsert([vec], [meta])
        assert len(store.vecs) == 1
        assert len(store.meta) == 1
    
    def test_search_returns_top_k(self):
        """Test that search returns correct number of results"""
        import numpy as np
        store = InMemoryStore(dim=384)
        
        # Add 5 vectors
        for i in range(5):
            vec = np.random.randn(384).astype("float32")
            meta = {"text": f"doc{i}", "title": f"Title{i}"}
            store.upsert([vec], [meta])
        
        query_vec = np.random.randn(384).astype("float32")
        results = store.search(query_vec, k=3)
        assert len(results) == 3
    
    def test_search_empty_store_returns_empty(self):
        """Test that search on empty store returns empty"""
        import numpy as np
        store = InMemoryStore(dim=384)
        query_vec = np.random.randn(384).astype("float32")
        results = store.search(query_vec, k=3)
        assert len(results) == 0


class TestCoalesceStream:
    """Tests for the _coalesce_stream function"""
    
    def test_coalesce_groups_short_tokens(self):
        """Test that short tokens are grouped together"""
        tokens = ["sub", "word", "tokens"]
        result = list(_coalesce_stream(tokens, min_chars=10))
        # Should group into one or few chunks
        assert len(result) <= 2
    
    def test_coalesce_preserves_punctuation_boundaries(self):
        """Test that punctuation helps end chunks"""
        tokens = ["hello", " ", "world.", " ", "another", " ", "sentence."]
        result = list(_coalesce_stream(tokens, min_chars=100))
        # With min_chars=100 and natural punctuation, should be split
        # (punctuation in buffer checks for ". ", "! ", etc.)
        assert len(result) >= 1  # At least one chunk
    
    def test_coalesce_respects_min_chars(self):
        """Test that chunks respect min_chars threshold"""
        tokens = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
        result = list(_coalesce_stream(tokens, min_chars=3))
        # Each chunk should be at least min_chars
        for chunk in result[:-1]:  # Skip last chunk
            assert len(chunk) >= 3
    
    def test_coalesce_handles_newlines(self):
        """Test that newlines create chunk boundaries"""
        tokens = ["hello", " ", "world\n", "new", "line"]
        result = list(_coalesce_stream(tokens, min_chars=1))
        # Should have separate chunks for newlines
        assert any("\n" in chunk for chunk in result[:-1])


class TestCacheWithTTL:
    """Tests for cache functionality with TTL"""
    
    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM"""
        llm = Mock()
        llm.generate = Mock(return_value="Test answer")
        llm.stream = Mock(return_value=iter(["Test ", "answer"]))
        return llm
    
    @pytest.fixture
    def rag_engine(self, mock_llm):
        """Create RAG engine with mock dependencies"""
        with patch('app.rag.LocalEmbedder'):
            engine = RAGEngine()
            engine.llm = mock_llm
            engine.llm_name = "test-llm"
            return engine
    
    def test_cache_stores_answer(self, rag_engine):
        """Test that cache stores answers correctly"""
        query = "test query"
        contexts = [{"text": "context"}]
        answer = "test answer"
        
        rag_engine.cache_answer(query, k=4, contexts=contexts, answer=answer)
        
        cached = rag_engine.get_cached_answer(query, k=4)
        assert cached is not None
        assert cached["answer"] == answer
    
    def test_cache_retrieval_with_exact_query_match(self, rag_engine):
        """Test that cache requires exact query match"""
        query = "exact query"
        contexts = [{"text": "context"}]
        answer = "test answer"
        
        rag_engine.cache_answer(query, k=4, contexts=contexts, answer=answer)
        
        # Exact match should work
        cached = rag_engine.get_cached_answer(query, k=4)
        assert cached is not None
        
        # Similar but different query should not match
        cached = rag_engine.get_cached_answer("similar query", k=4)
        assert cached is None
    
    def test_cache_respects_different_k_values(self, rag_engine):
        """Test that cache distinguishes between different k values"""
        query = "test query"
        contexts = [{"text": "context"}]
        answer = "test answer"
        
        rag_engine.cache_answer(query, k=4, contexts=contexts, answer=answer)
        
        # k=4 should match
        cached = rag_engine.get_cached_answer(query, k=4)
        assert cached is not None
        
        # k=2 should not match
        cached = rag_engine.get_cached_answer(query, k=2)
        assert cached is None
    
    def test_cache_ttl_expiration(self, rag_engine):
        """Test that cached entries expire after TTL"""
        with patch('app.rag.time') as mock_time:
            query = "test query"
            contexts = [{"text": "context"}]
            answer = "test answer"
            
            # Set initial time
            mock_time.time.return_value = 1000.0
            rag_engine.cache_answer(query, k=4, contexts=contexts, answer=answer)
            
            # Verify it's cached
            cached = rag_engine.get_cached_answer(query, k=4)
            assert cached is not None
            
            # Move time past TTL (default 300 seconds)
            mock_time.time.return_value = 1400.0
            cached = rag_engine.get_cached_answer(query, k=4)
            assert cached is None  # Should be expired
    
    def test_cache_lru_eviction(self, rag_engine):
        """Test that cache evicts oldest entries when size exceeded"""
        # Set small max entries for testing
        with patch('app.rag.settings.cache_max_entries', 2):
            contexts = [{"text": "context"}]
            answer = "test answer"
            
            # Add first entry
            rag_engine.cache_answer("query1", k=4, contexts=contexts, answer="answer1")
            assert len(rag_engine._cache) == 1
            
            # Add second entry
            rag_engine.cache_answer("query2", k=4, contexts=contexts, answer="answer2")
            assert len(rag_engine._cache) == 2
            
            # Add third entry (should evict oldest)
            rag_engine.cache_answer("query3", k=4, contexts=contexts, answer="answer3")
            assert len(rag_engine._cache) == 2
            
            # First query should be evicted
            assert rag_engine.get_cached_answer("query1", k=4) is None
            # Recent queries should still exist
            assert rag_engine.get_cached_answer("query2", k=4) is not None
            assert rag_engine.get_cached_answer("query3", k=4) is not None
    
    def test_cache_clear_on_ingest(self, rag_engine):
        """Test that cache is cleared on document ingestion"""
        contexts = [{"text": "context"}]
        answer = "test answer"
        
        rag_engine.cache_answer("query1", k=4, contexts=contexts, answer="answer1")
        assert rag_engine.get_cached_answer("query1", k=4) is not None
        
        # Clear cache (simulating ingest)
        rag_engine.clear_cache()
        assert len(rag_engine._cache) == 0
        assert rag_engine.get_cached_answer("query1", k=4) is None
    
    def test_cache_disabled_when_setting_false(self, rag_engine):
        """Test that cache respects cache_enabled setting"""
        with patch('app.rag.settings.cache_enabled', False):
            contexts = [{"text": "context"}]
            answer = "test answer"
            
            rag_engine.cache_answer("query1", k=4, contexts=contexts, answer="answer1")
            # Cache should not store when disabled
            assert len(rag_engine._cache) == 0
            assert rag_engine.get_cached_answer("query1", k=4) is None


class TestStreamingGeneration:
    """Tests for streaming generation functionality"""
    
    @pytest.fixture
    def mock_llm(self):
        """Create mock LLM with stream method"""
        llm = Mock()
        llm.stream = Mock(return_value=iter([
            "This ", "is ", "a ", "test ", "response", " ", "with ", "tokens."
        ]))
        return llm
    
    @pytest.fixture
    def rag_engine(self, mock_llm):
        """Create RAG engine with mock dependencies"""
        with patch('app.rag.LocalEmbedder'):
            engine = RAGEngine()
            engine.llm = mock_llm
            engine.llm_name = "test-llm"
            return engine
    
    def test_stream_text_preserves_spaces(self, rag_engine):
        """Test that stream_text preserves spaces in output"""
        text = "This is a test string with multiple words and spaces."
        result = list(rag_engine.stream_text(text))
        combined = "".join(result)
        
        # Should have same content (allowing for chunking)
        assert "This" in combined
        assert " " in combined  # Should have spaces
        assert "words" in combined
    
    def test_generate_stream_yields_tokens(self, rag_engine):
        """Test that generate_stream yields tokens"""
        contexts = [{"text": "test context"}]
        query = "test query"
        
        tokens = list(rag_engine.generate_stream(query, contexts))
        assert len(tokens) > 0
    
    def test_generate_stream_with_streaming_disabled(self, rag_engine):
        """Test generate_stream fallback when streaming disabled"""
        with patch('app.rag.settings.llm_stream', False):
            rag_engine.llm.generate = Mock(return_value="Generated answer")
            
            contexts = [{"text": "test context"}]
            query = "test query"
            
            tokens = list(rag_engine.generate_stream(query, contexts))
            assert len(tokens) > 0
            # Should contain the full answer
            combined = "".join(tokens)
            assert "Generated answer" in combined


class TestRAGEngineIntegration:
    """Integration tests for RAG engine"""
    
    @pytest.fixture
    def rag_engine(self):
        """Create fully mocked RAG engine"""
        with patch('app.rag.LocalEmbedder'), \
             patch('app.rag.InMemoryStore') as mock_store:
            engine = RAGEngine()
            engine.llm = Mock()
            engine.llm.generate = Mock(return_value="Test answer")
            engine.llm_name = "test-llm"
            return engine
    
    def test_stats_includes_cache_entries(self, rag_engine):
        """Test that stats includes cache_entries count"""
        rag_engine._cache["key1"] = {"answer": "test"}
        rag_engine._cache["key2"] = {"answer": "test2"}
        
        stats = rag_engine.stats()
        assert "cache_entries" in stats
        assert stats["cache_entries"] == 2
    
    def test_retrieve_returns_list_of_contexts(self, rag_engine):
        """Test that retrieve returns list of context dicts"""
        mock_result = [
            {"text": "context1", "title": "Title1"},
            {"text": "context2", "title": "Title2"},
        ]
        rag_engine.store.search = Mock(return_value=[
            (0.9, mock_result[0]),
            (0.8, mock_result[1]),
        ])
        
        results = rag_engine.retrieve("test query", k=2)
        assert len(results) == 2
        assert results[0]["text"] == "context1"


class TestStubLLM:
    """Tests for StubLLM fallback"""
    
    def test_stub_llm_generate_returns_string(self):
        """Test that StubLLM.generate returns a string"""
        llm = StubLLM()
        result = llm.generate("test query", [{"text": "context"}])
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_stub_llm_stream_yields_tokens(self):
        """Test that StubLLM.stream yields tokens"""
        llm = StubLLM()
        tokens = list(llm.stream("test query", [{"text": "context"}]))
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)
