"""Тема 5. Apache Arrow, Dask и Modin. Запуск: python lab.py (Python 3.12)."""
import gc
import os
import random
import string
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

os.environ["MODIN_ENGINE"] = "dask"
os.environ["MODIN_CPUS"] = "2"
os.environ["MODIN_NPARTITIONS"] = "4"

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
times = []


def timed(task, label, operation):
    start = perf_counter()
    result = operation()
    elapsed = perf_counter() - start
    times.append((task, label, elapsed))
    print(f"{task}. {label}: {elapsed:.4f} с")
    return result


def describe(frame):
    print(frame.dtypes)
    print(f"Глубокая память: {frame.memory_usage(deep=True).sum() / 2**20:.2f} МиБ")


def types_and_memory():
    # 1. Три строковых столбца, одинаковые данные в двух представлениях
    df = pd.DataFrame({key: rng.choice(values, 1_000_000).astype(object)
                       for key, values in {"city": ["Тула", "Москва", "Казань"],
                                           "group": ["A", "B", "C", "D"],
                                           "status": ["open", "closed"]}.items()})
    arrow = df.convert_dtypes(dtype_backend="pyarrow")
    describe(df)
    describe(arrow)
    a = timed(1, "object", lambda: df.groupby("city").size())
    b = timed(1, "Arrow", lambda: arrow.groupby("city").size())
    assert a.to_dict() == b.to_dict()
    print(a)

    # 2. ArrowDtype и StringDtype могут возвращать разные типы после операций.
    numbers = pd.Series([1, None, 3], dtype="int64[pyarrow]")
    texts = pd.Series(["abc", None, "xyz"], dtype=pd.ArrowDtype(pa.string()))
    other = texts.astype("string[pyarrow]")
    print(numbers)
    for s in (texts, other):
        print(repr(s.dtype), type(s.dtype).__name__, s.str.contains("a").dtype)
    sample = pd.DataFrame({"n": numbers, "s": texts})
    sample.to_parquet(DATA / "roundtrip.parquet", index=False)
    back = pd.read_parquet(DATA / "roundtrip.parquet", dtype_backend="pyarrow")
    pd.testing.assert_frame_equal(sample, back)
    print(back.dtypes)

    # 3. Поток IPC имитирует передачу таблицы из внешней системы.
    table = pa.table({"id": [1, None], "name": ["abc", "def"],
                      "stamp": [datetime(2024, 1, 1), None], "active": [True, None]})
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    incoming = pa.ipc.open_stream(sink.getvalue()).read_all()
    describe(incoming.to_pandas())
    describe(incoming.to_pandas(types_mapper=pd.ArrowDtype))


def csv_and_filter():
    # 4. Генерация CSV и чтение с двумя бэкендами
    n = 200_000
    rand = random.Random(42)
    descriptions = [None if rand.random() < 0.15 else
                    "".join(rand.choices(string.ascii_letters, k=rand.randint(20, 50)))
                    for _ in range(n)]
    frame = pd.DataFrame({"id": np.arange(n), "category": rng.choice(list("ABCD"), n),
                          "description": descriptions, "value": rng.normal(size=n)})
    path = DATA / "lab_data.csv"
    frame.to_csv(path, index=False)
    classic = pd.read_csv(path)
    arrow = pd.read_csv(path, dtype_backend="pyarrow")
    describe(classic)
    describe(arrow)
    assert arrow.description.isna().sum() == classic.description.isna().sum()

    # 5. Фильтр и среднее средствами Arrow
    table = pa.Table.from_pandas(arrow, preserve_index=False)
    print(table.schema, table.num_rows)
    mask = pc.and_(pc.greater(table["value"], 0), pc.not_equal(table["category"], "D"))
    filtered = table.filter(mask)
    out = filtered.to_pandas(types_mapper=pd.ArrowDtype)
    means = filtered.group_by("category").aggregate([("value", "mean")])
    result = means.to_pandas(types_mapper=pd.ArrowDtype).sort_values("category")
    assert all(isinstance(t, pd.ArrowDtype) for t in [*out.dtypes, *result.dtypes])
    check = classic.query("value > 0 and category != 'D'").groupby("category").value.mean()
    np.testing.assert_allclose(result.value_mean, check)
    print(len(out), result, result.dtypes, sep="\n")


def partitions():
    # 6. Временный каталог исключает повторное добавление старых фрагментов.
    n = 300_000
    sales = pd.DataFrame({
        "order_id": np.arange(n),
        "region": rng.choice(["North", "South", "West", "East"], n),
        "order_date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 731, n), unit="D"),
        "amount": rng.integers(1, 100001, n) / 100,
        "customer": [f"cust_{i}" for i in rng.integers(1, 50000, n)]
    })
    sales["year"] = sales.order_date.dt.year
    with TemporaryDirectory(dir=DATA) as temp:
        path = Path(temp) / "sales_parquet"
        pq.write_to_dataset(pa.Table.from_pandas(sales, preserve_index=False),
                            root_path=str(path), partition_cols=["region", "year"])
        a = pd.read_parquet(path, filters=[("region", "==", "North"), ("amount", ">", 500)])
        dataset = ds.dataset(path, format="parquet", partitioning="hive")
        north = ds.field("region") == "North"
        print("Фрагментов до и после отбора региона:", len(list(dataset.get_fragments())),
              len(list(dataset.get_fragments(filter=north))))
        b = dataset.to_table(filter=north & (ds.field("amount") > 500)).to_pandas(
            types_mapper=pd.ArrowDtype)
        print("Строк pandas и Arrow:", len(a), len(b))
        for col in a.columns:
            np.testing.assert_array_equal(a.sort_values("order_id")[col].to_numpy(),
                                          b.sort_values("order_id")[col].to_numpy())


def large_file():
    # 7 и 9. Формируем 5 млн строк по группам, не удерживая всю таблицу в RAM.
    path = DATA / "large.parquet"
    with pq.ParquetWriter(path, pa.schema([("id", pa.int64()), ("group_id", pa.int64()),
                                          ("amount", pa.int64())]), compression="snappy") as writer:
        for i in range(0, 5_000_000, 250_000):
            block = pd.DataFrame({"id": np.arange(i, i + 250_000),
                                  "group_id": rng.integers(0, 20, 250_000, dtype=np.int64),
                                  "amount": rng.integers(1, 10001, 250_000, dtype=np.int64)},
                                 dtype="int64[pyarrow]")
            writer.write_table(pa.Table.from_pandas(block, preserve_index=False))
    return path


def aggregate(frame):
    return frame[frame["amount"] > 5000].groupby("group_id")["amount"].sum()


def compare(path):
    # 7. Вычисление отложено до compute. Время включает чтение из файла.
    lazy = dd.read_parquet(path, split_row_groups=True)
    plan = aggregate(lazy)
    print("Число партиций:", lazy.npartitions, "Задач в графе:", len(plan.dask))
    assert lazy.npartitions > 1
    ref = timed(7, "pandas", lambda: aggregate(pd.read_parquet(path)))
    actual = timed(7, "Dask", lambda: plan.compute(scheduler="threads", num_workers=2))
    assert ref.to_dict() == actual.to_dict()

    # 9. Каждый вариант строит и выполняет весь запрос заново.
    readers = {
        "pandas NumPy": lambda: aggregate(pd.read_parquet(path)),
        "pandas Arrow": lambda: aggregate(pd.read_parquet(path, dtype_backend="pyarrow")),
        "Dask Arrow": lambda: aggregate(dd.read_parquet(
            path, dtype_backend="pyarrow", split_row_groups=True)).compute(
                scheduler="threads", num_workers=2)
    }
    for name, run in readers.items():
        result = timed(9, name, run)
        assert result.to_dict() == ref.to_dict()
    print(ref.sort_index())
    return ref


def modin_demo(path, ref):
    # 8. Одна функция для обеих библиотек. Материализация входит в замер.
    from distributed import Client, LocalCluster
    import modin.pandas as mpd

    with LocalCluster(n_workers=2, threads_per_worker=1, processes=False,
                      dashboard_address=None, memory_limit=0) as cluster, Client(cluster):
        def collect(frame):
            # Материализуем только итоговые двадцать групп.
            result = aggregate(frame).sort_index()
            return dict(zip(result.index, result.to_numpy(), strict=True))

        def run(lib):
            frame = lib.read_parquet(str(path))
            return collect(frame)

        for lib in (pd, mpd):
            result = timed(8, lib.__name__, lambda: run(lib))
            assert result == ref.to_dict()

        # Out-of-core: бюджет 16 МиБ для входного блока, без учёта среды Python.
        # Накопитель содержит только 20 сумм. Файл читается последовательно.
        file = pq.ParquetFile(path)
        budget = 16 * 2**20
        total = file.metadata.num_rows * 3 * 8
        assert total > budget
        sums = {}
        largest = 0
        for batch in file.iter_batches(batch_size=250_000):
            largest = max(largest, batch.nbytes)
            assert batch.nbytes <= budget
            part = collect(mpd.DataFrame(batch.to_pandas()))
            for group, value in part.items():
                sums[group] = sums.get(group, 0) + value
        assert sums == ref.to_dict()
        print("Объём значений, бюджет входа, самый большой блок (байт):", total, budget, largest)
        print("Суммы всех групп совпали.")


if __name__ == "__main__":
    types_and_memory()
    csv_and_filter()
    partitions()
    gc.collect()
    path = large_file()
    reference = compare(path)
    modin_demo(path, reference)
    pd.DataFrame(times, columns=["task", "engine", "seconds"]).to_csv(
        ROOT / "timings.csv", index=False)

