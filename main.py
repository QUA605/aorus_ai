from rag import ask

def main():

    print("AORUS Laptop Assistant")
    print("Type 'exit' to quit\n")

    while True:

        question = input("Question: ")

        if question.lower() in ["exit", "quit"]:
            break

        print("\nAnswer:")
        ask(question)
        print("\n")


if __name__ == "__main__":
    main()