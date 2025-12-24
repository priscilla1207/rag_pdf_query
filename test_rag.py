from rag_pipeline import setup_rag

def main():
    # Initialize RAG with some sample data
    sample_docs = [
        "Python is a high-level programming language.",
        "Python was created by Guido van Rossum and first released in 1991.",
        "Python's design philosophy emphasizes code readability with its notable use of significant whitespace.",
        "Python is dynamically typed and garbage-collected."
    ]
    
    rag = setup_rag(sample_docs)
    
    while True:
        question = input("\nAsk a question (or 'quit' to exit): ")
        if question.lower() in ['quit', 'exit']:
            break
            
        result = rag.query(question)
        print("\nAnswer:", result["answer"])
        print("\nSources:")
        for i, source in enumerate(result["sources"], 1):
            print(f"{i}. {source['content'][:150]}...")

if __name__ == "__main__":
    main()