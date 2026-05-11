import json
import logging

from contextengine.helpers import query_pinecone, create_mcp_message, call_llm_robust


def agent_context_librarian(mcp_message, client, index, embedding_model, namespace_context):
    logging.info("[Librarian] 已激活。正在分析意图...")
    try:
        requested_intent = mcp_message['content'].get('intent_query')
        if not requested_intent:
            raise ValueError("图书管理员要求 'intent_query' 在输入内容中.")

        results = query_pinecone(
            query_text=requested_intent,
            namespace=namespace_context,
            top_k=1,
            index=index,
            client=client,
            embedding_model=embedding_model
        )

        if results:
            match = results[0]
            logging.info(f"[Librarian] 找到蓝图 '{match['id']}' (Score: {match['score']:.2f})")
            blueprint_json = match['metadata']['blueprint_json']
            content = {"blueprint_json": blueprint_json}
        else:
            logging.warning("[Librarian] 未找到特定蓝图。返回默认值。")
            content = {"blueprint_json": json.dumps({"instruction": "Generate the content neutrally."})}

        return create_mcp_message("Librarian", content)
    except Exception as e:
        logging.error(f"[Librarian] 一个错误产生: {e}")
        raise e

def agent_researcher(mcp_message, client, index, generation_model, embedding_model, namespace_knowledge):
    logging.info("[Researcher] 已激活。正在调查主题...")
    try:
        topic = mcp_message['content'].get('topic_query')
        if not topic:
            raise ValueError("研究人员要求 'topic_query' 在输入内容中.")

        results = query_pinecone(
            query_text=topic,
            namespace=namespace_knowledge,
            top_k=3,
            index=index,
            client=client,
            embedding_model=embedding_model
        )

        if not results:
            logging.warning("[Researcher] 未找到相关信息.")
            return create_mcp_message("Researcher", {"facts": "No data found on the topic."})

        logging.info(f"[Researcher] Found {len(results)} relevant chunks. Synthesizing...")
        source_texts = [match['metadata']['text'] for match in results]
        system_prompt = """您是一个专家级AI研究专家。将提供的源文本综合成一个简明的、项目符号式的摘要，以回答用户的主题."""
        user_prompt = f"Topic: {topic}\n\nSources:\n" + "\n\n---\n\n".join(source_texts)

        findings = call_llm_robust(
            system_prompt,
            user_prompt,
            client=client,
            generation_model=generation_model
        )
        return create_mcp_message("Researcher", {"facts": findings})
    except Exception as e:
        logging.error(f"[Researcher] An error occurred: {e}")
        raise e

def agent_writer(mcp_message, client, generation_model):
    logging.info("[Writer] 已激活。正在将蓝图应用于原材料...")
    try:
        blueprint_data = mcp_message['content'].get('blueprint')
        facts_data = mcp_message['content'].get('facts')
        previous_content_data = mcp_message['content'].get('previous_content')

        blueprint_json_string = blueprint_data.get('blueprint_json') if isinstance(blueprint_data, dict) else blueprint_data
        facts = facts_data.get('facts') if isinstance(facts_data, dict) else facts_data
        previous_content = previous_content_data

        if not blueprint_json_string:
            raise ValueError("写作者要求在输入内容中包含“蓝图”.")

        if facts:
            source_material = facts
            source_label = "RESEARCH FINDINGS"
        elif previous_content:
            source_material = previous_content
            source_label = "PREVIOUS CONTENT (For Rewriting)"
        else:
            raise ValueError("写作者需要 'facts' or 'previous_content'.")

        system_prompt = f"""您是一个专业的内容生成人工智能。
                            您的任务是根据提供的源材料生成内容。
                            关键是，您必须根据以下语义蓝图来构建、风格化并限制您的输出.
                            
                            --- SEMANTIC BLUEPRINT (JSON) ---
                            {blueprint_json_string}
                            --- END SEMANTIC BLUEPRINT ---
                            
                            严格遵守蓝图的指示、风格指南和目标."""

        user_prompt = f"""  --- SOURCE MATERIAL ({source_label}) ---
                            {source_material}
                            --- END SOURCE MATERIAL ---
                            现在按照蓝图精确生成内容.
                        """

        final_output = call_llm_robust(
            system_prompt,
            user_prompt,
            client=client,
            generation_model=generation_model
        )
        return create_mcp_message("Writer", final_output)
    except Exception as e:
        logging.error(f"[Writer] An error occurred: {e}")
        raise e


def agent_summarizer(mcp_message, client, generation_model):
    logging.info("[Summarizer] 已激活开始压缩...")
    try:
        text = mcp_message['content'].get('text_to_summarize')
        objective = mcp_message['content'].get('summary_objective')

        if isinstance(text, dict):
            text = text.get('facts') or text.get('report') or str(text)

        system_prompt = "根据目标总结文本."
        user_prompt = f"Objective: {objective}\n\nText: {text}"

        summary = call_llm_robust(system_prompt, user_prompt, client, generation_model)
        return create_mcp_message("Summarizer", {"summary": summary})
    except Exception as e:
        logging.error(f"[Summarizer] Error: {e}")
        raise e