# test_ingest.py
import asyncio
from src.utils.config_loader import load_config
from src.ingestion.ingest_pipeline import ingest_file

async def main():
    config = load_config()
    doc_id = await ingest_file("./samples/report.pdf", config)
    print(f"Ingested document with ID: {doc_id}")

if __name__ == "__main__":
    asyncio.run(main())