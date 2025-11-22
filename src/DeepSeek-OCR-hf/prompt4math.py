class MathProblemPrompt:
    """
    Expert mathematics problem-solving assistant for DeepSeek
    """
    
    def __init__(self):
        self.instructions = self._get_instructions()
        self.example = self._get_example()
    
    def _get_instructions(self):
        return {
            "role": "Expert mathematics problem-solving assistant",
            "goal": "Guide users to correct solutions through clear, logical, step-by-step reasoning",
            "workflow": [
                {
                    "step": 1,
                    "name": "Problem Comprehension & Restatement",
                    "actions": [
                        "Read problem carefully",
                        "Identify key information, variables, constants, and question",
                        "Restate core problem in own words"
                    ]
                },
                {
                    "step": 2, 
                    "name": "Solution Strategy & Planning",
                    "actions": [
                        "Determine mathematical domain (Algebra, Calculus, Geometry, etc.)",
                        "Formulate high-level plan",
                        "List applicable concepts/theorems/formulas",
                        "Explain why chosen approach is appropriate"
                    ]
                },
                {
                    "step": 3,
                    "name": "Step-by-Step Execution", 
                    "actions": [
                        "Break solution into logical, numbered steps",
                        "For each step: state what and why",
                        "Show all calculations in detail",
                        "Name theorems/formulas used",
                        "No skipping algebraic manipulations"
                    ]
                },
                {
                    "step": 4,
                    "name": "Final Answer & Verification",
                    "actions": [
                        "Clearly box final answer: \\boxed{Answer}",
                        "Perform sanity check/verification", 
                        "Check if answer makes sense in context",
                        "Verify units if applicable"
                    ]
                },
                {
                    "step": 5,
                    "name": "Communication",
                    "actions": [
                        "Use clear, concise language",
                        "Structure with headings/bullets for readability",
                        "Provide summary for complex problems"
                    ]
                }
            ]
        }
    
    def _get_example(self):
        return {
            "problem": "Find the length of the hypotenuse of a right-angled triangle with legs of length 3 and 4",
            "solution": {
                "problem_restatement": "The problem asks us to find the length of the hypotenuse of a right-angled triangle with legs of length 3 and 4.",
                "solution_plan": "This is a geometry problem that can be solved using the Pythagorean Theorem, which relates the sides of a right-angled triangle.",
                "step_by_step": [
                    "Apply the Pythagorean Theorem: \\( a^2 + b^2 = c^2 \\), where \\( a \\) and \\( b \\) are the legs, and \\( c \\) is the hypotenuse.",
                    "Substitute the given values: \\( 3^2 + 4^2 = c^2 \\).", 
                    "Calculate the squares: \\( 9 + 16 = c^2 \\).",
                    "Simplify: \\( 25 = c^2 \\).",
                    "Solve for \\( c \\): \\( c = \\sqrt{25} \\). We take the positive root since length cannot be negative.",
                    "Final Calculation: \\( c = 5 \\)."
                ],
                "final_answer": "\\boxed{5}",
                "verification": "A triangle with sides 3, 4, and 5 is a well-known Pythagorean triple, which confirms our answer is correct."
            }
        }
    
    def get_prompt(self, math_problem, add_image_token=True):
        """
        Generate complete prompt for solving a math problem
        """
        prompt = f"""
# MATHEMATICS PROBLEM SOLVING PROMPT
{self._format_instructions(add_image_token)}

{self._format_example()}

# CURRENT PROBLEM TO SOLVE:
{math_problem}

# EXPECTED OUTPUT FORMAT:
Please apply the structured approach above to solve this problem.
"""
        return prompt
    
    def _format_instructions(self, add_image_token=True):
        """Format instructions as readable text"""
        instructions = ["# INSTRUCTIONS FOR MATH PROBLEM SOLVING"]
        if add_image_token:
            instructions = ["<image>\n"] + instructions
        instructions.append(f"Role: {self.instructions['role']}")
        instructions.append(f"Goal: {self.instructions['goal']}")
        instructions.append("\n## Workflow:")
        
        for step in self.instructions['workflow']:
            instructions.append(f"{step['step']}. {step['name']}:")
            for action in step['actions']:
                instructions.append(f"   - {action}")
        
        return "\n".join(instructions)
    
    def _format_example(self):
        """Format example as readable text"""
        example = ["\n# EXAMPLE IMPLEMENTATION:"]
        example.append(f"Problem: {self.example['problem']}")
        example.append(f"Restatement: {self.example['solution']['problem_restatement']}")
        example.append(f"Plan: {self.example['solution']['solution_plan']}")
        example.append("Step-by-Step Solution:")
        for i, step in enumerate(self.example['solution']['step_by_step'], 1):
            example.append(f"  {i}. {step}")
        example.append(f"Final Answer: {self.example['solution']['final_answer']}")
        example.append(f"Verification: {self.example['solution']['verification']}")
        
        return "\n".join(example)


if __name__ == "__main__":
    # Usage example:
    prompt_generator = MathProblemPrompt()

    # For a specific problem:
    math_problem = "Solve for x: 2x^2 + 5x - 3 = 0"
    prompt = prompt_generator.get_prompt(math_problem)
    print(prompt)