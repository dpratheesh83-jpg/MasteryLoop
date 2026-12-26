"""Idempotent deterministic demo/reference seed.

Run without arguments for an offline JSON preview, or with ``--database`` to
load the same records into PostgreSQL through the canonical models. Password
hashes are deterministic demo fixtures, not credentials for production use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid


def _uuid(value: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"masteryloop:{value}")


def _demo_password_hash(password: str) -> str:
    return hashlib.sha256(("masteryloop-demo-salt:" + password).encode()).hexdigest()


def demo_seed() -> dict:
    skills = [
        {
            "id": str(_uuid("skill:algebra")),
            "code": "ALGEBRA",
            "name": "Algebra foundations",
            "subject": "mathematics",
        },
        {
            "id": str(_uuid("skill:equations")),
            "code": "EQUATIONS",
            "name": "Linear equations",
            "subject": "mathematics",
        },
        {
            "id": str(_uuid("skill:functions")),
            "code": "FUNCTIONS",
            "name": "Functions",
            "subject": "mathematics",
        },
        {
            "id": str(_uuid("skill:geometry")),
            "code": "GEOMETRY",
            "name": "Geometry",
            "subject": "mathematics",
        },
    ]
    users = [
        {
            "id": str(_uuid(f"user:{email}")),
            "email": email,
            "role": role,
            "password_hash": _demo_password_hash("MasteryLoop2026!"),
        }
        for email, role in [
            ("admin.demo@masteryloop.ai", "admin"),
            ("psychometrician.demo@masteryloop.ai", "psychometrician"),
            ("author.demo@masteryloop.ai", "author"),
            ("educator.demo@masteryloop.ai", "educator"),
            ("learner.demo@masteryloop.ai", "learner"),
        ]
    ]
    classes = [
        {
            "id": str(_uuid("class:grade9")),
            "name": "Grade 9 Algebra Foundations",
            "educator_email": "educator.demo@masteryloop.ai",
        },
        {
            "id": str(_uuid("class:grade10")),
            "name": "Grade 10 Accelerated Mathematics",
            "educator_email": "educator.demo@masteryloop.ai",
        },
    ]
    learners = [
        {
            "id": str(_uuid(f"learner:{index}")),
            "external_ref": f"demo-learner-{index}",
            "display_name": f"Demo Learner {index}",
            "cohort": "demo",
            "user_email": "learner.demo@masteryloop.ai" if index == 0 else None,
        }
        for index in range(3)
    ]
    items = []
    for index in range(12):
        skill = skills[index % len(skills)]
        items.append(
            {
                "id": str(_uuid(f"item:{index}")),
                "item_code": f"DEMO-{index + 1:03d}",
                "stem_md": f"Demo mathematics item {index + 1}",
                "options": {
                    "A": {"text": "A", "misconception": "Review the operation order."},
                    "B": {"text": "B"},
                },
                "key": "A",
                "rationale_md": "Use the prerequisite skill and check the reasoning.",
                "skill_ids": [skill["id"]],
                "content_area": ["fundamentals", "application", "analysis"][index % 3],
                "state": "active",
                "origin": "human",
                "a": 1.0 + (index % 4) * 0.2,
                "b": -1.5 + index * 0.25,
                "c": 0.1,
                "param_version": 1,
                "exposure_count": 0,
            }
        )
    mastery = [
        {
            "learner_id": learner["id"],
            "skill_id": skill["id"],
            "estimate": 0.55 + 0.1 * (index % 3),
            "confidence": 0.5,
            "n_responses": 5,
            "model_version": "seed-v1",
        }
        for index, learner in enumerate(learners)
        for skill in skills[:2]
    ]
    parameter_history = [
        {
            "item_id": item["id"],
            "version": 1,
            "a": item["a"],
            "b": item["b"],
            "c": item["c"],
            "n_responses": 100,
            "point_biserial": 0.45,
        }
        for item in items
    ]
    return {
        "users": users,
        "skills": skills,
        "skill_edges": [
            {"prereq_id": skills[0]["id"], "skill_id": skills[1]["id"]},
            {"prereq_id": skills[0]["id"], "skill_id": skills[2]["id"]},
        ],
        "classes": classes,
        "learners": learners,
        "enrollments": [
            {"class_id": classes[index % 2]["id"], "learner_id": learner["id"]}
            for index, learner in enumerate(learners)
        ],
        "assessments": [
            {
                "id": str(_uuid("assessment:demo")),
                "code": "DEMO-ADAPTIVE",
                "title": "Demo adaptive mathematics assessment",
                "domain": "mathematics",
                "min_items": 3,
                "max_items": 8,
                "target_se": 0.3,
                "content_mix": {"fundamentals": 0.4, "application": 0.4, "analysis": 0.2},
            }
        ],
        "items": items,
        "item_param_history": parameter_history,
        "mastery": mastery,
    }


def seed_database() -> dict:
    """Insert missing demo rows and leave existing rows intact."""
    from sqlalchemy import select

    from masteryloop_common.db.base import SessionLocal
    from masteryloop_common.db.dag import assert_graph_is_acyclic, validate_dag_edge
    from masteryloop_common.db.models import (
        Assessment,
        Class,
        Enrollment,
        Item,
        ItemOrigin,
        ItemParamHistory,
        ItemState,
        Learner,
        Mastery,
        Skill,
        SkillEdge,
        User,
        UserRole,
    )

    data = demo_seed()
    with SessionLocal() as session:
        user_by_email = {}
        for row in data["users"]:
            user = session.scalar(select(User).where(User.email == row["email"]))
            if user is None:
                user = User(
                    id=_uuid(f"user:{row['email']}"),
                    email=row["email"],
                    password_hash=row["password_hash"],
                    role=UserRole(row["role"]),
                )
                session.add(user)
                session.flush()
            user_by_email[row["email"]] = user

        skill_by_code = {}
        skill_id_by_demo_id = {}
        for row in data["skills"]:
            skill = session.scalar(select(Skill).where(Skill.code == row["code"]))
            if skill is None:
                skill = Skill(
                    id=_uuid(f"skill:{row['code'].lower()}"),
                    code=row["code"],
                    name=row["name"],
                    subject=row["subject"],
                )
                session.add(skill)
                session.flush()
            skill_by_code[row["code"]] = skill
            skill_id_by_demo_id[row["id"]] = skill.id

        class_by_demo_id = {}
        for row in data["classes"]:
            class_row = session.scalar(select(Class).where(Class.name == row["name"]))
            if class_row is None:
                class_row = Class(
                    id=_uuid(f"class:{row['name']}"),
                    name=row["name"],
                    educator_id=user_by_email[row["educator_email"]].id,
                )
                session.add(class_row)
                session.flush()
            class_by_demo_id[row["id"]] = class_row.id

        learner_by_demo_id = {}
        for row in data["learners"]:
            learner = session.scalar(
                select(Learner).where(Learner.external_ref == row["external_ref"])
            )
            if learner is None:
                learner = Learner(
                    id=_uuid(f"learner:{row['external_ref']}"),
                    user_id=user_by_email[row["user_email"]].id if row["user_email"] else None,
                    external_ref=row["external_ref"],
                    display_name=row["display_name"],
                    cohort=row["cohort"],
                )
                session.add(learner)
                session.flush()
            learner_by_demo_id[row["id"]] = learner.id

        for row in data["enrollments"]:
            class_id = class_by_demo_id[row["class_id"]]
            learner_id = learner_by_demo_id[row["learner_id"]]
            if session.get(Enrollment, (class_id, learner_id)) is None:
                session.add(Enrollment(class_id=class_id, learner_id=learner_id))

        edges = [
            (edge.prereq_id, edge.skill_id) for edge in session.scalars(select(SkillEdge)).all()
        ]
        for row in data["skill_edges"]:
            prereq_id = skill_id_by_demo_id[row["prereq_id"]]
            skill_id = skill_id_by_demo_id[row["skill_id"]]
            if (prereq_id, skill_id) not in edges:
                validate_dag_edge(edges, prereq_id, skill_id)
                session.add(SkillEdge(prereq_id=prereq_id, skill_id=skill_id))
                edges.append((prereq_id, skill_id))
        assert_graph_is_acyclic(edges)

        item_by_demo_id = {}
        for row in data["items"]:
            item = session.scalar(select(Item).where(Item.item_code == row["item_code"]))
            if item is None:
                values = {
                    key: value
                    for key, value in row.items()
                    if key not in {"id", "skill_ids", "state", "origin"}
                }
                values["id"] = _uuid(f"item:{row['item_code']}")
                values["skill_ids"] = [
                    skill_id_by_demo_id[skill_id] for skill_id in row["skill_ids"]
                ]
                values["state"] = ItemState(row["state"])
                values["origin"] = ItemOrigin(row["origin"])
                item = Item(**values)
                session.add(item)
            item_by_demo_id[row["id"]] = item
        session.flush()

        for row in data["item_param_history"]:
            item = item_by_demo_id[row["item_id"]]
            history = session.get(ItemParamHistory, (item.id, row["version"]))
            if history is None:
                session.add(
                    ItemParamHistory(
                        item_id=item.id,
                        version=row["version"],
                        a=row["a"],
                        b=row["b"],
                        c=row["c"],
                        n_responses=row["n_responses"],
                        point_biserial=row["point_biserial"],
                    )
                )

        for row in data["assessments"]:
            if session.scalar(select(Assessment).where(Assessment.code == row["code"])) is None:
                values = {key: value for key, value in row.items() if key != "id"}
                session.add(Assessment(id=_uuid(f"assessment:{row['code']}"), **values))

        for row in data["mastery"]:
            learner_id = learner_by_demo_id[row["learner_id"]]
            skill_id = skill_id_by_demo_id[row["skill_id"]]
            if session.get(Mastery, (learner_id, skill_id)) is None:
                session.add(
                    Mastery(
                        learner_id=learner_id,
                        skill_id=skill_id,
                        estimate=row["estimate"],
                        confidence=row["confidence"],
                        n_responses=row["n_responses"],
                        model_version=row["model_version"],
                    )
                )
        session.commit()
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", action="store_true")
    args = parser.parse_args()
    data = seed_database() if args.database else demo_seed()
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
