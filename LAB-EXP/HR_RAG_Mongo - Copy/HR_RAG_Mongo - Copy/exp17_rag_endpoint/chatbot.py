"""
Exp 17 - Terminal version of the RAG endpoint (handy for quick tests)
Run:   python chatbot.py
"""
import rag

print("HR RAG chatbot - type 'exit' to quit\n")
while True:
    question = input("Employee: ").strip()
    if question.lower() == "exit":
        break
    if not question:
        continue
    result = rag.answer(question, session_id="terminal")

    print(f"\n---- Retrieved {len(result['retrieved'])} chunk(s) ----")
    for i, r in enumerate(result["retrieved"], start=1):
        print(f"[{i}] score {r['score']} | {r['title']}, page {r['page']}")
        print(f"    {r['text'][:200]}...")

    print("\nHR Bot:", result["answer"])
    for c in result["citations"]:
        print(f"   [{c['n']}] {c['title']}, page {c['page']}")
    print("-" * 70)
