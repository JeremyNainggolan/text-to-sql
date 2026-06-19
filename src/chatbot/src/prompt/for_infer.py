# src.prompts.for_infer.py

share_system_prompt = """You are an expert about text-to-SQL and pandas code."""

sql2sr_user_prompt = """SR is a piece of pandas-like code, which is a intermediate representation between the natural language and SQL.

I will provide you:
1. Schema: A python list and each element is a `table_name`.`column_name` string. It indicates that the table and column you could use in the SR.
2. SQL: The SQL that needed to be converted to SR

Your task is to generate valid SR which reflect the accurate logic in the SQL. Later, the SR will be converted to SQL.

sql = "{sql}"

Now generate the valid SR that display the reasoning process of generating SQL that can accurately answer the question:

```SR
[Your Answer]
```"""

mask_schema_user_prompt = """SR is a piece of pandas-like code. Your task is to mask all schema references (table.column) with [MASK] while keeping the logic structure.

I will provide you:
1. SR: The symbolic representation code

Your task is to replace all `table_name`.`column_name` references with [MASK], keeping the rest of the code structure intact.

```SR
{sr}
```

Now generate the masked SR:

```SR
[Your Answer]
```"""

fill_in_schema_user_prompt = """SR is a piece of pandas-like code, which is a intermediate representation between the natural language and SQL. It shows the logical reasoning process of text-to-SQL.

I'll provide you:
1. Schema: For each table, we will have a python list and each element is a `table_name`.`column_name` string to show all the schema in the database.
2. Highlighted Schema: a subset of Schema. You can consider it as a guess about the schema that used in the ground-truth SQL.
3. Question: the natural language answer you need to answer in the text-to-SQL process
4. Evidence: the oracle knowledge to help you generate the SR
5. Masked SR: An SR with the schema masked, leaving only the reasoning steps in text-to-SQL.

Your task is to refer to all the provided information and fill in the correct schema at the [MASK] positions in the masked SR.

DO NOT modify the logical template in the masked SR; you are only allowed to fill in the schema.

```Schema
{schema}
```

highlighted_schema = {highlighted_schema}

question = "{question}"

evidence = "{evidence}"

```Masked SR
{masked_sr}
```

Now, fill in the masked SR and give me the final SR:

```SR
[Your Answer]
```"""

sr2sr_user_prompt = """SR is a piece of pandas-like code, which is a intermediate representation between the natural language and SQL.

An effective piece of SR should reflect the accurate logic in the text-to-SQL process and help the subsequent generation of the SQL that can answer the question accurately.

I will provide you:
1. Schema: A python list and each element is a `table_name`.`column_name` string.
2. Column description: For each column in the schema, a column description is given to describe the column meaning, column type and example values.
3. Question: the natural language answer you need to answer in the text-to-SQL process
4. Evidence: the oracle knowledge to help you generate the SR
5. SR: SR that show the logic of the text-to-SQL process. It may contain errors which could lead to errors in the subsequent SQL generation.

Your task is to check the given SR and modify it when needed. The final goal is to generate valid SR which reflect the accurate logic in the text-to-SQL.

Please pay attention that:
1. SR ignore 'join' action. Do not generate 'join' action.
2. In the generated SR, only select the thing that request in the question. Do not select any non-requested stuff.
3. The filter condition in the 'where' function doesn't directly match the text in the question. Reference the example values in column description.

schema = {schema_list}

```column description
{column_description}
```

question = "{question}"

evidence = "{evidence}"

```SR
{sr}
```

Now generate the valid SR that display the reasoning process of generating SQL that can accurately answer the question:

```SR
[Your Answer]
```"""

system_prompt = """You are an expert SQLite SQL query generator.
Given a database schema, an optional evidence hint, and a natural language question,
generate a syntactically correct and semantically accurate SQLite SQL query.
Always wrap your final SQL inside ```sqlite ... ``` code blocks."""

initial_sql_prompt = """You are given a SQLite database schema, an optional evidence hint, and a natural language question. Your task is to generate a correct SQLite SQL query that answers the question.

### Instructions:
- Use only the tables and columns present in the schema below.
- If a column or table name contains spaces, wrap it in backticks (e.g. `column name`).
- Use JOIN when data from multiple tables is needed.
- Use WHERE, GROUP BY, ORDER BY, HAVING, and LIMIT as appropriate.
- Do NOT use columns or tables that are not in the schema.
- If the evidence provides hints about values or mappings, use them.
- Always wrap your final SQL query inside ```sqlite ... ```.

### Database Schema:
{schema}

{rag_block}### Evidence:
{evidence}

### Question:
{question}

### SQL Query:
"""

rag_example_block = """### Similar Example (for reference only):
Question : {rag_question}
Evidence : {rag_evidence}
SQL      : {rag_sql}

"""

ft_sr_to_sql = """You are an expert SQLite SQL generator. 
Given a refined SR (Symbolic Representation in pandas-like code), database schema, foreign key relationships, column descriptions, and a question, generate the final correct SQLite SQL query.

The SR shows the logical steps to answer the question. Convert it to valid SQLite SQL.

### Schema:
{schema}

### Foreign Keys:
{fk_dic}

### Column Descriptions:
{column_description}

### Question:
{question}

### Evidence:
{evidence}

### SR (Action Trajectory):
{sr}

Generate the final SQL query that implements the logic shown in the SR above.
Remember to only generate the SQL Query.
"""