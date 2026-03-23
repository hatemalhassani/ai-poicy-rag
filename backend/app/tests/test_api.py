def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_ingest_and_ask(client):
    r = client.post("/api/ingest")
    assert r.status_code == 200
    # Ask a deterministic question
    r2 = client.post("/api/ask", json={"query":"What is the refund window for small appliances?"})
    assert r2.status_code == 200
    data = r2.json()
    assert "citations" in data and len(data["citations"]) > 0
    assert "answer" in data and isinstance(data["answer"], str)

def test_ask_missing_query(client):
    """Test /api/ask with missing query parameter"""
    r = client.post("/api/ask", json={"k": 4})
    assert r.status_code == 422  # Validation error

def test_ask_with_custom_k(client):
    """Test /api/ask with custom k parameter for retrieval"""
    r = client.post("/api/ask", json={"query": "warranty", "k": 2})
    assert r.status_code == 200
    data = r.json()
    assert "answer" in data
    assert len(data.get("citations", [])) <= 2

def test_ask_stream_endpoint(client):
    """Test /api/ask/stream endpoint returns SSE formatted response"""
    r = client.post(
        "/api/ask/stream",
        json={"query": "What is the warranty policy?", "k": 4}
    )
    assert r.status_code == 200
    # Check content type is text/event-stream
    assert "text/event-stream" in r.headers.get("content-type", "")
    
    # Parse SSE events
    content = r.text
    assert "event: meta" in content
    assert "event: token" in content or "event: done" in content
    assert "data: " in content

def test_ask_stream_cached_answer(client):
    """Test /api/ask/stream returns cached answer on repeated queries"""
    query = {"query": "What is the refund window for small appliances?", "k": 4}
    
    # First request (not cached)
    r1 = client.post("/api/ask", json=query)
    assert r1.status_code == 200
    first_answer = r1.json()["answer"]
    
    # Second request (should be cached)
    r2 = client.post("/api/ask/stream", json=query)
    assert r2.status_code == 200
    content = r2.text
    # Check for cached meta event
    assert '"cached": true' in content

def test_ask_stream_has_proper_spacing(client):
    """Test that streamed answers preserve spacing in tokens"""
    r = client.post(
        "/api/ask/stream",
        json={"query": "warranty policy", "k": 2}
    )
    assert r.status_code == 200
    
    # Extract token data
    lines = r.text.split('\n')
    tokens = []
    for line in lines:
        if line.startswith('data:') and '"type": "token"' in line:
            # Parse JSON from data line
            data_json = line.replace('data: ', '')
            import json
            try:
                event = json.loads(data_json)
                if "content" in event:
                    tokens.append(event["content"])
            except:
                pass
    
    # Verify tokens have proper spacing (not all concatenated)
    if tokens:
        combined = "".join(tokens)
        # Should have spaces in output
        assert " " in combined, "No spaces found in streamed tokens"

def test_metrics_endpoint(client):
    """Test /api/metrics endpoint returns cache stats"""
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    assert "cache_entries" in data
    assert isinstance(data["cache_entries"], int)
    assert data["cache_entries"] >= 0
