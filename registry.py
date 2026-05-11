import logging

from contextengine import agents


class AgentRegistry:
    def __init__(self):
        self.registry = {
            "Librarian": agents.agent_context_librarian,
            "Researcher": agents.agent_researcher,
            "Writer": agents.agent_writer,
        }

    def \
            get_handler(self, agent_name, client, index, generation_model, embedding_model, namespace_context,
                    namespace_knowledge):
        handler_func = self.registry.get(agent_name)
        if not handler_func:
            logging.error(f"Agent '{agent_name}' not found in registry.")
            raise ValueError(f"Agent '{agent_name}' not found in registry.")

        if agent_name == "Librarian":
            return lambda mcp_message: handler_func(mcp_message, client=client, index=index,
                                                    embedding_model=embedding_model,
                                                    namespace_context=namespace_context)
        elif agent_name == "Researcher":
            return lambda mcp_message: handler_func(mcp_message, client=client, index=index,
                                                    generation_model=generation_model, embedding_model=embedding_model,
                                                    namespace_knowledge=namespace_knowledge)
        elif agent_name == "Writer":
            return lambda mcp_message: handler_func(mcp_message, client=client, generation_model=generation_model)
        else:
            return handler_func

    def get_capabilities_description(self):
        return """
                可用代理及其所需输入。
                关键：您必须使用为每个代理提供的确切输入键名称。
                
                1. AGENT: Librarian
                   ROLE: Retrieves Semantic Blueprints (style/structure instructions).
                   INPUTS:
                     - "intent_query": (String) A descriptive phrase of the desired style.
                   OUTPUT: The blueprint structure (JSON string).
                
                2. AGENT: Researcher
                   ROLE: Retrieves and synthesizes factual information on a topic.
                   INPUTS:
                     - "topic_query": (String) The subject matter to research.
                   OUTPUT: Synthesized facts (String).
                
                3. AGENT: Writer
                   ROLE: Generates or rewrites content by applying a Blueprint to source material.
                   INPUTS:
                     - "blueprint": (String/Reference) The style instructions (usually from Librarian).
                     - "facts": (String/Reference) Factual information (usually from Researcher).
                     - "previous_content": (String/Reference) Existing text for rewriting.
                   OUTPUT: The final generated text (String).
                """

AGENT_TOOLKIT = AgentRegistry()