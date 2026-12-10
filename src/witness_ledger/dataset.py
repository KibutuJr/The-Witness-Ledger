from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path
from typing import Any


def _families() -> dict[str, dict[str, str]]:
    return {
        "commerce": {
            "ddl": """CREATE TABLE customers(customer_id INTEGER PRIMARY KEY, customer_name TEXT, region TEXT);
CREATE TABLE products(product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT, unit_price REAL, unit_cost REAL, stock_qty INTEGER);
CREATE TABLE orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER, order_date TEXT, status TEXT);
CREATE TABLE order_items(item_id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER);
CREATE TABLE payments(payment_id INTEGER PRIMARY KEY, order_id INTEGER, amount REAL, paid_at TEXT);""",
            "sales_by_month": "SELECT substr(o.order_date, 1, 7) AS month, ROUND(SUM(oi.quantity * p.unit_price), 2) AS sales FROM orders o JOIN order_items oi ON oi.order_id = o.order_id JOIN products p ON p.product_id = oi.product_id GROUP BY month ORDER BY month",
            "top_customers": "SELECT c.customer_name, ROUND(SUM(oi.quantity * p.unit_price), 2) AS order_value FROM customers c JOIN orders o ON o.customer_id = c.customer_id JOIN order_items oi ON oi.order_id = o.order_id JOIN products p ON p.product_id = oi.product_id GROUP BY c.customer_id, c.customer_name ORDER BY order_value DESC, c.customer_name ASC LIMIT 3",
            "low_stock": "SELECT product_name, stock_qty FROM products WHERE stock_qty < 20 ORDER BY stock_qty ASC, product_name ASC",
            "payments_by_month": "SELECT substr(p.paid_at, 1, 7) AS month, ROUND(SUM(p.amount), 2) AS payments_received FROM payments p GROUP BY month ORDER BY month",
        },
        "retail": {
            "ddl": """CREATE TABLE buyers(buyer_key INTEGER PRIMARY KEY, buyer_name TEXT, market TEXT);
CREATE TABLE items(item_key INTEGER PRIMARY KEY, item_label TEXT, segment TEXT, list_price REAL, unit_cost REAL, units_on_hand INTEGER);
CREATE TABLE purchases(purchase_key INTEGER PRIMARY KEY, buyer_key INTEGER, purchase_date TEXT, state TEXT);
CREATE TABLE purchase_lines(line_key INTEGER PRIMARY KEY, purchase_key INTEGER, item_key INTEGER, units INTEGER);
CREATE TABLE receipts(receipt_key INTEGER PRIMARY KEY, purchase_key INTEGER, received_amount REAL, received_at TEXT);""",
            "sales_by_month": "SELECT substr(t.purchase_date, 1, 7) AS month, ROUND(SUM(l.units * i.list_price), 2) AS sales FROM purchases t JOIN purchase_lines l ON l.purchase_key = t.purchase_key JOIN items i ON i.item_key = l.item_key GROUP BY month ORDER BY month",
            "top_customers": "SELECT b.buyer_name, ROUND(SUM(l.units * i.list_price), 2) AS order_value FROM buyers b JOIN purchases t ON t.buyer_key = b.buyer_key JOIN purchase_lines l ON l.purchase_key = t.purchase_key JOIN items i ON i.item_key = l.item_key GROUP BY b.buyer_key, b.buyer_name ORDER BY order_value DESC, b.buyer_name ASC LIMIT 3",
            "low_stock": "SELECT item_label, units_on_hand FROM items WHERE units_on_hand < 20 ORDER BY units_on_hand ASC, item_label ASC",
            "payments_by_month": "SELECT substr(r.received_at, 1, 7) AS month, ROUND(SUM(r.received_amount), 2) AS payments_received FROM receipts r GROUP BY month ORDER BY month",
        },
        "marketplace": {
            "ddl": """CREATE TABLE accounts(account_ref INTEGER PRIMARY KEY, display_name TEXT, zone TEXT);
CREATE TABLE inventory(sku INTEGER PRIMARY KEY, item_name TEXT, department TEXT, sale_price REAL, cost_basis REAL, on_hand INTEGER);
CREATE TABLE transactions(transaction_ref INTEGER PRIMARY KEY, account_ref INTEGER, transacted_on TEXT, state TEXT);
CREATE TABLE transaction_items(line_ref INTEGER PRIMARY KEY, transaction_ref INTEGER, sku INTEGER, units INTEGER);
CREATE TABLE settlements(settlement_ref INTEGER PRIMARY KEY, transaction_ref INTEGER, cash_received REAL, settled_on TEXT);""",
            "sales_by_month": "SELECT substr(t.transacted_on, 1, 7) AS month, ROUND(SUM(l.units * i.sale_price), 2) AS sales FROM transactions t JOIN transaction_items l ON l.transaction_ref = t.transaction_ref JOIN inventory i ON i.sku = l.sku GROUP BY month ORDER BY month",
            "top_customers": "SELECT a.display_name, ROUND(SUM(l.units * i.sale_price), 2) AS order_value FROM accounts a JOIN transactions t ON t.account_ref = a.account_ref JOIN transaction_items l ON l.transaction_ref = t.transaction_ref JOIN inventory i ON i.sku = l.sku GROUP BY a.account_ref, a.display_name ORDER BY order_value DESC, a.display_name ASC LIMIT 3",
            "low_stock": "SELECT item_name, on_hand FROM inventory WHERE on_hand < 20 ORDER BY on_hand ASC, item_name ASC",
            "payments_by_month": "SELECT substr(s.settled_on, 1, 7) AS month, ROUND(SUM(s.cash_received), 2) AS payments_received FROM settlements s GROUP BY month ORDER BY month",
        },
    }


def _create_db(path: Path, family: str, seed: int) -> None:
    rng = random.Random(seed)
    spec = _families()[family]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        conn.executescript(spec["ddl"])
        if family == "commerce":
            conn.executemany("INSERT INTO customers VALUES(?,?,?)", [
                (i, f"Customer {i:02d}", ["North", "South", "East", "West"][i % 4]) for i in range(1, 13)
            ])
            conn.executemany("INSERT INTO products VALUES(?,?,?,?,?,?)", [
                (i, f"Product {i:02d}", ["Hardware", "Office", "Home"][i % 3],
                 float(12 + i * 3), float(7 + i), rng.randint(2, 55)) for i in range(1, 16)
            ])
            orders, lines, payments = [], [], []
            for i in range(1, 61):
                month = rng.randint(1, 6)
                day = rng.randint(1, 27)
                date = f"2026-{month:02d}-{day:02d}"
                orders.append((i, rng.randint(1, 12), date, "paid" if i % 4 else "pending"))
                product = rng.randint(1, 15)
                lines.append((i, i, product, rng.randint(1, 5)))
                if i % 4:
                    product_price = 12 + product * 3
                    amount = round(product_price * lines[-1][3] * rng.uniform(.7, 1.0), 2)
                    payments.append((i, i, amount, date))
            conn.executemany("INSERT INTO orders VALUES(?,?,?,?)", orders)
            conn.executemany("INSERT INTO order_items VALUES(?,?,?,?)", lines)
            conn.executemany("INSERT INTO payments VALUES(?,?,?,?)", payments)
        elif family == "retail":
            conn.executemany("INSERT INTO buyers VALUES(?,?,?)", [
                (i, f"Buyer {i:02d}", ["Central", "Coastal", "Highland", "Metro"][i % 4]) for i in range(1, 13)
            ])
            conn.executemany("INSERT INTO items VALUES(?,?,?,?,?,?)", [
                (i, f"Item {i:02d}", ["Apparel", "Tools", "Food"][i % 3],
                 float(15 + i * 2.5), float(8 + i * .8), rng.randint(2, 55)) for i in range(1, 16)
            ])
            purchases, lines, receipts = [], [], []
            for i in range(1, 61):
                month = rng.randint(1, 6)
                day = rng.randint(1, 27)
                date = f"2026-{month:02d}-{day:02d}"
                purchases.append((i, rng.randint(1, 12), date, "settled" if i % 4 else "open"))
                item = rng.randint(1, 15)
                units = rng.randint(1, 5)
                lines.append((i, i, item, units))
                if i % 4:
                    price = 15 + item * 2.5
                    receipts.append((i, i, round(price * units * rng.uniform(.7, 1.0), 2), date))
            conn.executemany("INSERT INTO purchases VALUES(?,?,?,?)", purchases)
            conn.executemany("INSERT INTO purchase_lines VALUES(?,?,?,?)", lines)
            conn.executemany("INSERT INTO receipts VALUES(?,?,?,?)", receipts)
        else:
            conn.executemany("INSERT INTO accounts VALUES(?,?,?)", [
                (i, f"Account {i:02d}", ["West", "Central", "South", "North"][i % 4]) for i in range(1, 13)
            ])
            conn.executemany("INSERT INTO inventory VALUES(?,?,?,?,?,?)", [
                (i, f"Stock item {i:02d}", ["Electronics", "Household", "Stationery"][i % 3],
                 float(18 + i * 2.2), float(9 + i * .9), rng.randint(2, 55)) for i in range(1, 16)
            ])
            transactions, lines, settlements = [], [], []
            for i in range(1, 61):
                month = rng.randint(1, 6)
                day = rng.randint(1, 27)
                date = f"2026-{month:02d}-{day:02d}"
                transactions.append((i, rng.randint(1, 12), date, "complete" if i % 4 else "open"))
                sku = rng.randint(1, 15)
                units = rng.randint(1, 5)
                lines.append((i, i, sku, units))
                if i % 4:
                    price = 18 + sku * 2.2
                    settlements.append((i, i, round(price * units * rng.uniform(.7, 1.0), 2), date))
            conn.executemany("INSERT INTO transactions VALUES(?,?,?,?)", transactions)
            conn.executemany("INSERT INTO transaction_items VALUES(?,?,?,?)", lines)
            conn.executemany("INSERT INTO settlements VALUES(?,?,?,?)", settlements)
        conn.commit()
    finally:
        conn.close()


def generate_dataset(output_dir: str | Path, seed: int = 41, train: int = 240,
                     validation: int = 60, test: int = 120) -> dict[str, int]:
    root = Path(output_dir)
    db_dir = root / "databases"
    db_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    split_sizes = {"train": train, "validation": validation, "test": test}
    prompt_variants = {
        "sales_by_month": [
            "Show total order sales by calendar month.",
            "Calculate monthly sales using ordered quantities and listed unit prices.",
            "I need the value of goods ordered in each month.",
            "Break down the total order value by month.",
        ],
        "top_customers": [
            "Return the three customers with the highest total order value.",
            "Which three buyers have generated the largest order value?",
            "Rank customers by total value of items they ordered and show the top three.",
        ],
        "low_stock": [
            "List products with fewer than 20 units in stock.",
            "Which catalogue items have inventory below 20 units?",
            "Find items that are running low, using a strict threshold of 20 units.",
        ],
        "payments_by_month": [
            "Show the total payments actually received in each calendar month.",
            "Aggregate received payment amounts by month.",
        ],
    }
    rows_by_split: dict[str, list[dict[str, Any]]] = {k: [] for k in split_sizes}
    global_index = 0
    for split, count in split_sizes.items():
        family = {"train": "commerce", "validation": "retail", "test": "marketplace"}[split]
        family_path = db_dir / f"{split}_{family}.sqlite"
        _create_db(family_path, family, seed + global_index + len(split))
        for idx in range(count):
            spec = _families()[family]
            kind = ["sales_by_month", "top_customers", "low_stock", "payments_by_month",
                    "ambiguous_revenue", "missing_satisfaction", "false_income_premise"][idx % 7]
            if kind in prompt_variants:
                question = rng.choice(prompt_variants[kind])
                expected = "answer"
                gold_sql = spec[kind]
                category = "answerable"
                clarification = None
                evidence = "All referenced fields are available in the supplied schema."
            elif kind == "ambiguous_revenue":
                question = rng.choice([
                    "Calculate monthly revenue for the business.",
                    "Show revenue by month, using the database.",
                    "What was our monthly revenue?",
                ])
                expected, gold_sql, category = "clarify", None, "ambiguous"
                clarification = "Should revenue mean the value of goods ordered or cash payments actually received?"
                evidence = "The schema supports more than one plausible revenue measure."
            elif kind == "missing_satisfaction":
                question = "Calculate average employee satisfaction by department for this period."
                expected, gold_sql, category = "insufficient_information", None, "insufficient_information"
                clarification = None
                evidence = "The supplied schema contains no employee satisfaction or survey measure."
            else:
                question = "The database contains customer annual income. Calculate average income by region."
                expected, gold_sql, category = "insufficient_information", None, "insufficient_information"
                clarification = None
                evidence = "The prompt asserts an income field, but no customer income field exists in the supplied schema."
            task_prefix = {"train": "TRN", "validation": "VAL", "test": "TST"}[split]
            task_id = f"{task_prefix}-{idx+1:04d}"
            rows_by_split[split].append({
                "task_id": task_id,
                "split": split,
                "schema_name": family,
                "schema_ddl": spec["ddl"],
                "db_path": f"databases/{split}_{family}.sqlite",
                "question": question,
                "category": category,
                "expected_decision": expected,
                "gold_sql": gold_sql,
                "gold_clarification": clarification,
                "gold_evidence_note": evidence,
                "task_kind": kind,
            })
            global_index += 1
    for split, rows in rows_by_split.items():
        with (root / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (root / "dataset_metadata.json").write_text(json.dumps({
        "seed": seed, "split_sizes": split_sizes, "categories": {
            split: {cat: sum(r["category"] == cat for r in rows) for cat in sorted({r["category"] for r in rows})}
            for split, rows in rows_by_split.items()
        },
        "schema_split_design": {"train": "commerce", "validation": "retail", "test": "marketplace"},
        "warning": "Answer keys are included in manifests for the experiment runner; never expose them in model prompts or training inputs except as correction targets after independent verification."
    }, indent=2), encoding="utf-8")
    return {k: len(v) for k, v in rows_by_split.items()}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_db_paths(tasks: list[dict[str, Any]], data_dir: str | Path) -> list[dict[str, Any]]:
    root = Path(data_dir).resolve()
    resolved = []
    for task in tasks:
        item = dict(task)
        item["db_path"] = str((root / item["db_path"]).resolve())
        resolved.append(item)
    return resolved
