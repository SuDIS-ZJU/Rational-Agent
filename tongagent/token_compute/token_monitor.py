class GlobalTokenManager:
    _total_input = 0
    _total_output = 0
    
    @classmethod
    def add(cls, input_tokens=0, output_tokens=0):
        if input_tokens:
            cls._total_input += int(input_tokens)
        if output_tokens:
            cls._total_output += int(output_tokens)
        
    @classmethod
    def reset(cls):
        cls._total_input = 0
        cls._total_output = 0
        
    @classmethod
    def get_report(cls):
        return {
            "prompt_tokens": cls._total_input,
            "completion_tokens": cls._total_output,
            "task_total_tokens": cls._total_input + cls._total_output
        }
        
    @classmethod
    def print_status(cls):
        print(f"[TokenMonitor] Current Total: {cls._total_input + cls._total_output} (In: {cls._total_input} / Out: {cls._total_output})")
