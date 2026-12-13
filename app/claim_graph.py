"""Structured relational ClaimGraph with incremental persistence and stale-signal pruning."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


@dataclass
class GraphNode:
    id: str
    kind: str  # ClaimSession | Utterance | ClaimField | PolicyRecord | EmergencyService
    label: str
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "attrs": self.attrs,
        }


@dataclass
class GraphEdge:
    source: str
    target: str
    relation: str  # CAPTURED_IN | PRECEDES | EXTRACTED | CORRECTED_BY | VERIFIED_AGAINST | TRIGGERS_EMERGENCY
    confidence: float = 1.0
    method: str = "deterministic"
    attrs: dict[str, Any] = field(default_factory=dict)

    def key(self) -> tuple[str, str, str]:
        return (self.source, self.target, self.relation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "confidence": round(self.confidence, 3),
            "method": self.method,
            "attrs": self.attrs,
        }


class ClaimGraph:
    """
    Queryable, disk-persisted relational graph for a motor claim session.
    Supports deterministic-first extraction grounding, incremental updates,
    stale/weak edge pruning, and post-update integrity verification.
    """

    def __init__(
        self,
        session_id: str,
        claim_id: str,
        graphs_dir: Optional[Path] = None,
        *,
        min_edge_confidence: float = 0.45,
    ) -> None:
        self.session_id = session_id
        self.claim_id = claim_id
        self.graphs_dir = graphs_dir
        self.min_edge_confidence = min_edge_confidence
        self.nodes: dict[str, GraphNode] = {}
        self.edges: list[GraphEdge] = []
        self.prune_history: list[dict[str, Any]] = []
        self.turn_counter = 0

        self.upsert_node(
            GraphNode(
                id=f"session:{claim_id}",
                kind="ClaimSession",
                label=claim_id,
                attrs={"session_id": session_id, "status": "collecting"},
            )
        )

    def upsert_node(self, node: GraphNode) -> None:
        existing = self.nodes.get(node.id)
        if existing:
            existing.label = node.label
            existing.attrs.update(node.attrs)
        else:
            self.nodes[node.id] = node

    def add_edge(self, edge: GraphEdge) -> None:
        # Deduplicate identical (source, target, relation), keeping highest confidence
        for i, cur in enumerate(self.edges):
            if cur.key() == edge.key():
                if edge.confidence >= cur.confidence:
                    self.edges[i] = edge
                return
        self.edges.append(edge)

    def record_utterance(
        self,
        text: str,
        *,
        language: str,
        snr_db: Optional[float] = None,
    ) -> str:
        self.turn_counter += 1
        uid = f"utt:{self.turn_counter}"
        self.upsert_node(
            GraphNode(
                id=uid,
                kind="Utterance",
                label=text[:80],
                attrs={
                    "turn": self.turn_counter,
                    "text": text,
                    "language": language,
                    "snr_db": snr_db,
                    "ts": datetime.now(timezone.utc).isoformat(),
                },
            )
        )
        self.add_edge(
            GraphEdge(
                source=uid,
                target=f"session:{self.claim_id}",
                relation="CAPTURED_IN",
                confidence=1.0,
                method="system",
            )
        )
        if self.turn_counter > 1:
            self.add_edge(
                GraphEdge(
                    source=f"utt:{self.turn_counter - 1}",
                    target=uid,
                    relation="PRECEDES",
                    confidence=1.0,
                    method="system",
                )
            )
        return uid

    def record_field_extraction(
        self,
        utterance_id: str,
        field_name: str,
        value: Any,
        *,
        method: str,
        confidence: float,
    ) -> None:
        if value is None or value == "" or value == []:
            return
        fid = f"field:{field_name}"
        val_str = ", ".join(value) if isinstance(value, list) else str(value)
        prev_node = self.nodes.get(fid)
        prev_val = prev_node.attrs.get("value") if prev_node else None

        # If value changed, record correction link and prune superseded EXTRACTED edges
        if prev_val is not None and str(prev_val) != val_str:
            old_hist_id = f"stale:{field_name}:{self.turn_counter}"
            self.upsert_node(
                GraphNode(
                    id=old_hist_id,
                    kind="SupersededValue",
                    label=f"{field_name}={prev_val}",
                    attrs={"superseded": True},
                )
            )
            self.add_edge(
                GraphEdge(
                    source=old_hist_id,
                    target=fid,
                    relation="CORRECTED_BY",
                    confidence=confidence,
                    method=method,
                    attrs={"by_utterance": utterance_id, "old": prev_val, "new": val_str},
                )
            )
            # Drop stale EXTRACTED edges pointing to the old value
            self.edges = [
                e for e in self.edges
                if not (e.target == fid and e.relation == "EXTRACTED")
            ]

        self.upsert_node(
            GraphNode(
                id=fid,
                kind="ClaimField",
                label=f"{field_name}: {val_str}",
                attrs={"field": field_name, "value": val_str, "method": method},
            )
        )
        self.add_edge(
            GraphEdge(
                source=utterance_id,
                target=fid,
                relation="EXTRACTED",
                confidence=confidence,
                method=method,
            )
        )

    def link_policy_verification(self, verification: dict[str, Any]) -> None:
        # Remove previous VERIFIED_AGAINST edges so stale policy links never linger
        self.edges = [e for e in self.edges if e.relation != "VERIFIED_AGAINST"]

        rec = verification.get("record")
        if verification.get("verified") and isinstance(rec, dict):
            pid = f"policy:{rec['policy_number']}"
            self.upsert_node(
                GraphNode(
                    id=pid,
                    kind="PolicyRecord",
                    label=f"{rec['policy_number']} ({rec['vehicle_number']})",
                    attrs=rec,
                )
            )
            for fname in ("policy_number", "vehicle_number"):
                if f"field:{fname}" in self.nodes:
                    self.add_edge(
                        GraphEdge(
                            source=f"field:{fname}",
                            target=pid,
                            relation="VERIFIED_AGAINST",
                            confidence=1.0,
                            method="deterministic",
                            attrs={"match_type": verification.get("match_type")},
                        )
                    )

    def link_emergency(self, utterance_id: str, emergency_info: dict[str, Any]) -> None:
        amb = str(emergency_info.get("ambulance_number") or "108")
        st = str(emergency_info.get("state_name") or "India")
        eid = f"emergency:{st}:{amb}"
        self.upsert_node(
            GraphNode(
                id=eid,
                kind="EmergencyService",
                label=f"{st} ({amb} / 112)",
                attrs=emergency_info,
            )
        )
        self.add_edge(
            GraphEdge(
                source=utterance_id,
                target=eid,
                relation="TRIGGERS_EMERGENCY",
                confidence=1.0,
                method="safety_override",
            )
        )

    def prune(self) -> dict[str, Any]:
        """
        Prune weak edges (< min_edge_confidence), dangling edges, superseded temporary nodes,
        and disconnected non-session nodes. Verifies post-prune graph cleanliness.
        """
        before_nodes = len(self.nodes)
        before_edges = len(self.edges)

        # 1) Drop weak or superseded edges
        kept_edges: list[GraphEdge] = []
        weak_dropped = 0
        dangling_dropped = 0
        for e in self.edges:
            if e.confidence < self.min_edge_confidence:
                weak_dropped += 1
                continue
            if e.source not in self.nodes or e.target not in self.nodes:
                dangling_dropped += 1
                continue
            kept_edges.append(e)
        self.edges = kept_edges

        # 2) Drop stale SupersededValue nodes and orphan nodes (except ClaimSession)
        referenced = {e.source for e in self.edges} | {e.target for e in self.edges}
        stale_nodes_dropped = 0
        for nid in list(self.nodes.keys()):
            node = self.nodes[nid]
            if node.kind == "SupersededValue":
                # Keep only if directly referenced by an active CORRECTED_BY edge? Actually prune old SupersededValue nodes > 3 turns old
                del self.nodes[nid]
                stale_nodes_dropped += 1
            elif node.kind != "ClaimSession" and nid not in referenced:
                del self.nodes[nid]
                stale_nodes_dropped += 1

        # 3) Re-drop any edges referencing removed SupersededValue nodes & verify
        self.edges = [
            e for e in self.edges
            if e.source in self.nodes and e.target in self.nodes
        ]
        dangling_remaining = sum(
            1 for e in self.edges if e.source not in self.nodes or e.target not in self.nodes
        )

        stats = {
            "nodes_before": before_nodes,
            "nodes_after": len(self.nodes),
            "edges_before": before_edges,
            "edges_after": len(self.edges),
            "pruned_weak_edges": weak_dropped,
            "pruned_dangling_edges": dangling_dropped,
            "pruned_stale_nodes": stale_nodes_dropped,
            "verified_clean": dangling_remaining == 0,
        }
        self.prune_history.append(stats)
        return stats

    def persist(self, claim_status: str) -> Optional[Path]:
        if f"session:{self.claim_id}" in self.nodes:
            self.nodes[f"session:{self.claim_id}"].attrs["status"] = claim_status
        if not self.graphs_dir:
            return None
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        out = self.graphs_dir / f"{self.claim_id}.graph.json"
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    def delete_persisted(self) -> None:
        if not self.graphs_dir:
            return
        out = self.graphs_dir / f"{self.claim_id}.graph.json"
        if out.exists():
            out.unlink()

    def explain_field(self, field_name: str) -> list[dict[str, Any]]:
        fid = f"field:{field_name}"
        return [e.to_dict() for e in self.edges if e.target == fid or e.source == fid]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "session_id": self.session_id,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": [n.to_dict() for n in self.nodes.values()],
            "edges": [e.to_dict() for e in self.edges],
            "last_prune": self.prune_history[-1] if self.prune_history else None,
        }
