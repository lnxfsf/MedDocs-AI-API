from rag_service import search_document_chunks

results = search_document_chunks(
    question="Koji su rezultati krvne slike i vrijednost hemoglobina?",
    user_id="66c0389f-52bc-4b35-b4a3-a7b44873c3e2",
    limit=5,
)

print(f"\nPronađeno chunkova: {len(results)}")

for item in results:
    print("\n------------------------")
    print("Dokument:", item["filename"])
    print("Stranica:", item["page_number"])
    print("Relevantnost:", item["score"])
    print("Tekst:", item["text"][:500])