"""Независимая проверка файла ответа по исходным parquet: python tests/check_answer.py answer.csv requests"""
import sys

import polars as pl

answer = pl.read_csv(sys.argv[1], schema_overrides={"item_ids": pl.String})
requests = pl.read_parquet(f"data/{sys.argv[2]}.parquet")
catalog = pl.read_parquet("data/catalog.parquet")
assert answer.columns == ["request_id", "item_ids"]
assert answer["request_id"].equals(requests["request_id"].cast(pl.String)), "не те запросы"

rows = (
    answer.with_columns(pl.col("item_ids").fill_null("").str.split(" "))
    .explode("item_ids")
    .filter(pl.col("item_ids") != "")
    .with_columns(item_id=pl.col("item_ids").cast(pl.Int32))
    .join(requests, on="request_id")
)
assert rows.select("request_id", "item_id").is_unique().all(), "повторы в списке"
assert (rows["item_id"] != rows["anchor_item_id"]).all(), "в выдаче опорное объявление"
anchor = catalog.rename({"item_id": "anchor_item_id"})
checked = rows.join(catalog, on="item_id").join(anchor, on="anchor_item_id", suffix="_anchor")
assert checked.height == rows.height, "в выдаче неактивные объявления"
assert (checked["microcat_id"] == checked["microcat_id_anchor"]).all(), "чужая микрокатегория"
assert (checked["region_id"] == checked["region_id_anchor"]).all(), "чужой регион"
messages = (
    pl.scan_parquet("data/history.parquet")
    .filter(pl.col("event_type") == "first_text_message")
    .select("user_id", "item_id")
    .collect(engine="streaming")
)
assert rows.join(messages, on=["user_id", "item_id"], how="semi").height == 0, "уже писали продавцу"
lengths = rows.group_by("request_id").len()["len"]
assert lengths.max() <= 10
print(f"OK: запросов {answer.height}, полных списков по 10 - {(lengths == 10).sum()}, "
      f"короче 10 - {(lengths < 10).sum()}, пустых - {answer.height - len(lengths)}")
