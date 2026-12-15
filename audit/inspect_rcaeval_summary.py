from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/external/RCAEval")

for system in ["re2ob", "re2ss", "re2tt"]:
    folders = sorted(p for p in root.glob(system + "*") if p.is_dir())

    print("\n" + "=" * 80)
    print("SYSTEME :", system, "| Nombre de cas :", len(folders))

    for folder in folders[:3]:
        print("\nCAS :", folder.name)

        for file in sorted(folder.rglob("*.parquet")):
            try:
                pf = pq.ParquetFile(file)
                print("\nFICHIER :", file.name)
                print("LIGNES :", pf.metadata.num_rows)
                print("COLONNES :", pf.schema_arrow.names)
            except Exception as e:
                print("ERREUR :", file, e)

        for file in folder.rglob("*.txt"):
            print("\nFICHIER TEXTE :", file.name)
            print(file.read_text(encoding="utf-8", errors="replace")[:1000])
