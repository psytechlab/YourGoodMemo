import os
import json
import argparse
import random
from datetime import datetime
from dotenv import load_dotenv
from pathlib import Path

import yaml

from src.llm_client import LLMClient
from src.conversation_manager import ConversationManager
from src.reasoner import Narrator, Reasoner, DummyNarrator, DummyReasoner
from src.container import Container

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Simulate psychotherapy session")
    parser.add_argument("--reasoner", type=str, default="random", choices=["random", "llm", "dummy"], help="Type of reasoner to use")
    parser.add_argument("--mode", type=str, default="dialog", choices=["dialog", "monologue"], help="Generation mode: dialog or monologue")
    parser.add_argument("--anchors_path", type=str, default="data/anchors.yaml", help="Path to anchors file")
    parser.add_argument("--filler_topics_path", type=str, default="data/filler_topics.yaml", help="Path to filler topics file")
    parser.add_argument("--filler_instruction_path", type=str, default="prompts/filler_instruction.txt", help="Path to filler instruction file")
    parser.add_argument("--user_base_model", type=str, default="mistral-nemo:12b", help="Model name for user LLM")
    parser.add_argument("--turns", type=int, default=8, help="Number of turns (pairs of friend and user utterances)")
    parser.add_argument("--user_prompt_path", type=str, default=Path.cwd()/"prompts/user_prompt.txt", help="Path to user persona prompt")
    parser.add_argument("--character_path", type=str, default=Path.cwd()/"data/characters/александр_лебедев.txt", help="Path to user persona description")
    parser.add_argument("--output_dir", type=str, default=Path.cwd()/"output/dialogues", help="Output directory for dialogues")
    parser.add_argument("--dialogue_id", type=str, default="id_1", help="ID of the dialogue")
    parser.add_argument("--author_id", type=str, default="александр_лебедев", help="Author ID for monologue mode")
    args = parser.parse_args()

    # LLM Config
    base_url = os.getenv("OPENAI_API_BASE_URL")
    if not base_url:
        base_url = "http://localhost:11434/v1"
        print("OPENAI_API_BASE_URL не найден, Ollama по умолчанию")

    auth_token = os.getenv("OPENAI_API_KEY")
    if not auth_token:
        auth_token = "dummy"
        print("OPENAI_API_KEY не найден, заглушка dummy")
    friend_model = os.getenv("OPENAI_MODEL_NAME")

    # Общий промпт
    with open("prompts/general_prompt.txt", "r", encoding="utf-8") as f:
        general_prompt = f.read()

    with open(args.filler_instruction_path, "r", encoding="utf-8") as f:
        filler_instruction = f.read()

    with open("prompts/sides.yaml", "r", encoding="utf-8") as f:
        sides = yaml.safe_load(f)

    # Narrator отвечает за структуру блоков
    if args.reasoner == "random":
        narrator = Narrator(args.anchors_path, args.filler_topics_path, args.filler_instruction_path)
    else:
        narrator = DummyNarrator()

    # Reasoner отвечает только за директиву
    if args.reasoner == "random":
        reasoner = Reasoner(args.anchors_path, args.filler_instruction_path)
    else:
        reasoner = DummyReasoner()

    # Режимы
    if args.mode == "dialog":
        # friend
        with open("prompts/friend_prompt.txt", "r", encoding="utf-8") as f:
            friend_specific = f.read()
        friend_system_prompt = friend_specific + "\n\n" + general_prompt
        friend_user = LLMClient(model_name=friend_model, base_url=base_url, auth_token=auth_token, system_prompt=friend_system_prompt)
        # Менеджер получает first_message для первой фразы
        friend_manager = ConversationManager(
            friend_user,
            friend_system_prompt,
            filler_instruction=filler_instruction,
            sides=sides,
            first_message="The session is starting. Greet your friend and begin the first topic of the chat.",
        )

        # user
        with open(args.user_prompt_path, "r", encoding="utf-8") as f:
            user_specific = f.read()
        with open(args.character_path, "r", encoding="utf-8") as f:
            character_plist = f.read()
        user_persona = user_specific.format(character_plist)
        user_persona = user_persona + "\n\n" + general_prompt
        user_llm = LLMClient(model_name=args.user_base_model, base_url=base_url, auth_token=auth_token, system_prompt=user_persona)
        # У user нет своего первого сообщения.
        user_manager = ConversationManager(
            user_llm,
            user_persona,
            filler_instruction=filler_instruction,
            sides=sides,
        )
        author_manager = None

    elif args.mode == "monologue":
        # author
        with open("prompts/monologue_prompt.txt", "r", encoding="utf-8") as f:
            monologue_specific = f.read()
        with open(f"data/characters/{args.author_id}.txt", "r", encoding="utf-8") as f:
            character_profile = f.read()
        monologue_specific = monologue_specific.format(character_profile=character_profile)
        monologue_system_prompt = monologue_specific + "\n\n" + general_prompt
        author_user = LLMClient(model_name=args.user_base_model, base_url=base_url, auth_token=auth_token, system_prompt=monologue_system_prompt)
        author_manager = ConversationManager(
            author_user,
            monologue_system_prompt,
            filler_instruction=filler_instruction,
            sides=sides,
            first_message="Start your personal notes. Write your first entry.",
        )

        friend_manager = None
        user_manager = None

    # # Container
    # container = {
    #     "id": args.dialogue_id,
    #     "meta": {
    #         "mode": args.mode,
    #         "author": args.author_id
    #     },
    #     "utterances": []
    # }

    container = Container(
    dialogue_id=args.dialogue_id,
    mode=args.mode,
    author=args.author_id,
)

    # Simulation state
    transcript = []
    previous_anchor_id = None

    print(f"Starting simulation for {args.turns} turns...")

    for turn in range(1, args.turns + 1):

        block_type, block_directive, anchor_id, topic, length, block_id = narrator.think(
            previous_anchor_id=previous_anchor_id
        )
        directive = reasoner.think(block_type=block_type, anchor_id=anchor_id, topic=topic)

        # side выбирается на блок 
        if args.mode == "dialog":
            initiator = random.choice(["user", "friend"])
            user_side = "initiator" if initiator == "user" else "respondent"
            friend_side = "respondent" if initiator == "user" else "initiator"
        else:
            author_side = "initiator"

        # Монолог
        if args.mode == "monologue":
            author_response = author_manager.get_response(
                directive=directive,
                side=author_side,
                is_filler=(block_type == "filler"),
            )

            if not author_response:
                print(f"Turn {turn}: author failed to generate response.")
                break

            log_entry = f"Turn {turn}/{args.turns} - author: {author_response}\n"
            transcript.append(log_entry)
            print(f"Turn {turn}/{args.turns} - author: {author_response}")

            container.add_utterance(
                role="author",
                text=author_response,
                anchor_id=anchor_id,
                directive=directive,
                step=turn,
                block_id=block_id,
                side=author_side,
            )
            # container["utterances"].append({
            #     "role": "author",
            #     "text": author_response,
            #     "annotation": {
            #         "anchor_id": anchor_id,
            #         "directive": directive,
            #     },
            #     "meta": {
            #         "step": turn,
            #         "block_id": block_id,
            #         "side": author_side,
            #     }
            # })

            previous_anchor_id = anchor_id
            continue

        # Диалог
        else:
            # Генерация ответа друга, если у пользователя уже есть реплика, передаём её другу
            incoming_for_friend = None
            if user_manager and user_manager.history:
                incoming_for_friend = user_manager.history[-1]["content"]

            friend_response = friend_manager.get_response(
                directive=directive,
                side=friend_side,
                is_filler=(block_type == "filler"),
                incoming_message=incoming_for_friend,
            )

            if not friend_response:
                print(f"Turn {turn}: friend failed to generate response.")
                break

            log_entry = f"Turn {turn}/{args.turns} - friend: {friend_response}\n"
            transcript.append(log_entry)
            print(f"Turn {turn}/{args.turns} - friend: {friend_response}")

            container.add_utterance(
                role="friend",
                text=friend_response,
                anchor_id=anchor_id,
                directive=directive,
                step=turn,
                block_id=block_id,
                side=friend_side,
            )
            # container["utterances"].append({
            #     "role": "friend",
            #     "text": friend_response,
            #     "annotation": {
            #         "anchor_id": anchor_id,
            #         "directive": directive,
            #     },
            #     "meta": {
            #         "step": turn,
            #         "block_id": block_id,
            #         "side": friend_side,
            #     }
            # })

            # Генерация ответа пользователя, передаём реплику друга в user_manager
            user_response = user_manager.get_response(
                directive=directive,
                side=user_side,
                is_filler=(block_type == "filler"),
                incoming_message=friend_response,
            )

            if not user_response:
                print(f"Turn {turn}: user failed to generate response.")
                break

            log_entry = f"Turn {turn}/{args.turns} - user: {user_response}\n"
            transcript.append(log_entry)
            print(f"Turn {turn}/{args.turns} - user: {user_response}")

            container.add_utterance(
                role="user",
                text=user_response,
                anchor_id=anchor_id,
                directive=directive,
                step=turn,
                block_id=block_id,
                side=user_side,
            )
            # container["utterances"].append({
            #     "role": "user",
            #     "text": user_response,
            #     "annotation": {
            #         "anchor_id": anchor_id,
            #         "directive": directive,
            #     },
            #     "meta": {
            #         "step": turn,
            #         "block_id": block_id,
            #         "side": user_side,
            #     }
            # })

            previous_anchor_id = anchor_id

    # Container в JSON
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"dialogue_{args.dialogue_id}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        # json.dump(container, f, ensure_ascii=False, indent=2)
        json.dump(container.to_dict(), f, ensure_ascii=False, indent=2)

    print(f"\nDialogue saved to {output_file}")

    transcript_file = output_dir / f"dialogue_{args.dialogue_id}_transcript.txt"
    with open(transcript_file, "w", encoding="utf-8") as f:
        f.write("\n".join(transcript))

    print(f"Transcript saved to {transcript_file}")


if __name__ == "__main__":
    main()