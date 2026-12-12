
from ai_service import answer_question_groq
from rag_service import search_document_chunks

question = "Koja je vrijednost hemoglobina i koji je referentni opseg?"

user_id = "66c0389f-52bc-4b35-b4a3-a7b44873c3e2"

# 1. Pronađi relevantne djelove dokumenata u Qdrant-u
chunks = search_document_chunks(
    question=question,
    user_id=user_id,
    limit=5,
)

print(f"Pronađeno chunkova: {len(chunks)}")

# 2. Pošalji pitanje i pronađeni kontekst Groq-u
result = answer_question_groq(question, chunks)

# 3. Prikaži odgovor
print("\n========== MEDDOCS AI ODGOVOR ==========\n")
print(result["answer"])

print("\n========== IZVORI ==========\n")
for source in result.get("sources", []):
    print(f'{source["filename"]} — strana {source["page_number"]}')
