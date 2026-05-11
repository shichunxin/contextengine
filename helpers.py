import logging

import tiktoken
from openai import APIError
from tenacity import retry, wait_random_exponential, stop_after_attempt


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def call_llm_robust(goal, system_prompt, client, generation_model,json_mode=False):
    logging.info("尝试调用大型语言模型...")
    try:
        response_format = {"type": "json_object"} if json_mode else {"type": "text"}
        response = client.chat.completions.create(
            model=generation_model,
            response_format=response_format,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": goal}
            ]
        )
        logging.info("LLM call successful.")
        return response.choices[0].message.content.strip()
    except APIError as e:
        logging.error(f"OpenAI API错误在call_llm_robust: {e}")
        raise e
    except Exception as e:
        logging.error(f"发生了意外错误在call_llm_robust: {e}")
        raise e

@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def get_embedding(text, client, embedding_model):
    text = text.replace("\n", " ")
    try:
        response = client.embeddings.create(input=[text], model=embedding_model)
        return response.data[0].embedding
    except APIError as e:
        logging.error(f"OpenAI API错误 get_embedding: {e}")
        raise e
    except Exception as e:
        logging.error(f"发生了意外错误在et_embedding: {e}")
        raise e

def create_mcp_message(sender, content, metadata=None):
    return {
        "protocol_version": "2.0 (Context Engine)",
        "sender": sender,
        "content": content,
        "metadata": metadata or {}
    }

def count_tokens(text, model="gpt-5"):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

def query_pinecone(query_text, namespace, top_k, index, client, embedding_model):
    logging.info(f"查询Pinecone namespace '{namespace}'...")
    try:
        query_embedding = get_embedding(query_text, client=client, embedding_model=embedding_model)
        response = index.query(
            vector=query_embedding,
            namespace=namespace,
            top_k=top_k,
            include_metadata=True
        )
        logging.info("Pinecone查询成功.")
        return response['matches']
    except Exception as e:
        logging.error(f"错误查询Pinecone (Namespace: {namespace}): {e}")
        raise e