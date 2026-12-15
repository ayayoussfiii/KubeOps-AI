"""GraphRAG-lite: past incidents in Qdrant, searched around the suspect in the call graph.

The knowledge base is SIMULATED. Replace it with real resolved incidents
(same JSON fields) through KUBEOPS_KB=path/to/incidents.json.
Text is embedded with fastembed (meaning); falls back to a hashing vectorizer (words).
"""
import json
import logging
import os
import random

import networkx as nx
from qdrant_client import QdrantClient, models
from sklearn.feature_extraction.text import HashingVectorizer

from common.graph import EDGES, NODES

CALL_GRAPH = nx.DiGraph(EDGES)
DIM = 256
_vectorizer = HashingVectorizer(n_features=DIM, alternate_sign=False)

FIXES = {"cpu": "raised the CPU limit and added one replica",
         "latency": "added one replica and reviewed connection pools",
         "errors": "rolled back the latest deployment"}


def hash_embed(texts):
    return _vectorizer.transform(texts).toarray().tolist()


def load_embedder():
    """Returns (function texts -> vectors, "semantic" or "words")."""
    if os.environ.get("KUBEOPS_EMBED") != "hash":
        try:
            from fastembed import TextEmbedding
            model = TextEmbedding("BAAI/bge-small-en-v1.5")
            return (lambda texts: [v.tolist() for v in model.embed(texts)]), "semantic"
        except Exception as exc:
            logging.warning("semantic embeddings unavailable, matching words only: %s", exc)
    return hash_embed, "words"


def describe(service, symptom, description=""):
    return f"service {service} symptom {symptom}. {description}".strip()


def simulated_incidents():
    rng = random.Random(0)
    return [{"id": f"KB{i:03d}", "service": s, "symptom": y, "resolution": FIXES[y],
             "minutes_to_fix": rng.randint(8, 90)}
            for i, (s, y) in enumerate((s, y) for s in NODES for y in FIXES)]


class KnowledgeBase:
    def __init__(self):
        path = os.environ.get("KUBEOPS_KB")
        if path:
            with open(path, encoding="utf-8") as f:
                self.incidents = json.load(f)
        else:
            self.incidents = simulated_incidents()
        url = os.environ.get("QDRANT_URL")
        self.client = (QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"))
                       if url else QdrantClient(":memory:"))
        if self.client.collection_exists("incidents"):
            self.client.delete_collection("incidents")
        self.embed, self.embedding = load_embedder()
        vectors = self.embed([describe(i["service"], i["symptom"], i.get("description", ""))
                              for i in self.incidents])
        self.client.create_collection("incidents", vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE))
        self.client.upsert("incidents", [models.PointStruct(
            id=n, vector=v, payload=i)
            for n, (i, v) in enumerate(zip(self.incidents, vectors))])

    def search(self, service, symptom, k=3):
        near = [service, *CALL_GRAPH.predecessors(service), *CALL_GRAPH.successors(service)]
        only_near = models.Filter(must=[models.FieldCondition(
            key="service", match=models.MatchAny(any=near))])
        hits = self.client.query_points("incidents", query=self.embed([describe(service, symptom)])[0],
                                        query_filter=only_near, limit=k).points
        return [{**h.payload, "similarity": round(h.score, 3)} for h in hits]


_kb = None


def knowledge_base():
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


def export_to_neo4j(incidents, driver=None):
    """Writes the call graph and past incidents to Neo4j (NEO4J_URI/USER/PASSWORD)."""
    if driver is None:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(
            os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]))
    with driver.session() as session:
        for a, b in EDGES:
            session.run("MERGE (a:Service {name:$a}) MERGE (b:Service {name:$b}) "
                        "MERGE (a)-[:CALLS]->(b)", a=a, b=b)
        for i in incidents:
            session.run("MERGE (s:Service {name:$service}) MERGE (i:Incident {id:$id}) "
                        "SET i.symptom=$symptom, i.resolution=$resolution MERGE (i)-[:AFFECTED]->(s)",
                        service=i["service"], id=i["id"], symptom=i["symptom"],
                        resolution=i["resolution"])


if __name__ == "__main__":
    export_to_neo4j(simulated_incidents())
    print("exported to Neo4j")
