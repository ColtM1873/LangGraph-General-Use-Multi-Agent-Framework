This is the general-use LangGraph multi-agent framework here.

### How to use
To run the code and access agent, one should install modules imported first.
Then check through the multi_agent.py file, cause the variable names used are very expressive, every annotation is used for running code guidence instead of code annotation.
Check through every annotation in the multi_agent.py and fill in necessary fields.
Then open up the .env file to fill in fields as annotation guidance.

### Features
The whole framework holds a very strict KV Cache preserving policy.
None of the system_message or tools binding will be changed through out the execution of the frameword
And there is built-in automatic periodical summerization,
as a strategy against the memory U-curve, or so called "lost in the middle"
There is also automatic chat history summerization and swap when you are nearing the max context length of your api provider.
And the periodical summerization and whole history summerization nonetheless preserves the KV Cache.
Which aims to give you persistence and maximum llm capability over your very chat-history context.

### Fundamental Capabilities
Nonetheless, the agent framework here provides short-term AND long-term history, which will memorize your preference
and automatically append your references when available

#### May you find delight when interacting with agents!
