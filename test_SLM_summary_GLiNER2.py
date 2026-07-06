from gliner2 import GLiNER2

extractor = GLiNER2.from_pretrained("fastino/gliner2-large-v1")

schema = (
    extractor.create_schema()
    .classification(
        "main_intent",
        [
            "request_recommendation",
            "ask_for_more_information",
            "share_preference",
            "share_reading_status",
            "compare_formats",
            "describe_habit",
            "unknown"
        ]
    )
    .entities({
        "book_title": "Book titles mentioned by the user",
        "media_format": "Media formats such as audiobook, e-book, Kindle, paperback",
        "genre": "Genres or categories such as fiction or non-fiction",
        "activity_context": "Situational contexts such as commute, multitasking, listening, reading",
        "preference_statement": "User preference, interest, liking, or subjective evaluation",
        "reason_statement": "Reason or explanation for a preference or behavior",
        "habit_statement": "Repeated behavior or habit described by the user"
    })
    .structure("message_key_info")
        .field("topic", dtype="str")
        .field("requested_action", dtype="str")
        .field("current_state", dtype="list")
        .field("preferences", dtype="list")
        .field("mentioned_items", dtype="list")
        .field("context", dtype="list")
        .field("reasons", dtype="list")
        .field("habits", dtype="list")
)

texts = [
    "I'm looking for some new fiction audiobook recommendations. I've been enjoying audiobooks a lot lately, especially during my daily commute.",
    "I'm already reading Gone Girl on my Kindle, but The Nightingale sounds interesting. Can you tell me more about it?",
    "I've been noticing that I tend to splurge on luxury items, especially when it comes to clothing and accessories, but I'm trying to cut back on unnecessary expenses. For my birthday last month, I treated myself to a designer watch for $800, which is a special occasion. I know it's a lot, but it's something I've always wanted, and I figured it was a good excuse to indulge. Can you suggest some affordable alternatives to luxury brands for clothing and accessories, so I can still look stylish without breaking the bank?",
    "I've been pretty busy with setting up my LLC, getting a business license, and creating a website. It's been a lot to learn, but I'm getting there. I actually had a meeting with a potential client recently, and it went well. They're considering hiring me for a project, so fingers crossed!",
    "I'm also concerned about finding a place to live in Vancouver. Do you have any recommendations for finding a shared apartment or homestay? By the way, I submitted my application to UBC on February 10th, and I'm really hoping to get in.",
    "I'm planning to do some research on the startup and their technology beforehand, and prepare a list of questions to ask during the demo. I'm really interested in learning more about the applications of AI-powered chatbots in customer service, and how they can be used to improve customer experience.",
    "I'm looking for some healthy smoothie recipes to try out after my Saturday morning HIIT class, which I just started taking today. Do you have any recommendations?",
    "I think I'll try out TV Time or Trakt. I've heard good things about those apps. Do you have any recommendations on how to prioritize what I want to watch? I feel like there's just too much good content out there and not enough time to watch it all.",
    "It's fascinating to see how the significance of colors in Chinese culture has been adapted and incorporated into modern life. I wonder if there are any other cultures that place such importance on colors?",
    "I've noticed that I tend to retain more information from audiobooks than e-books, maybe because audiobooks are more engaging or because I can multitask while listening to them. I've started taking notes while listening to audiobooks, especially if it's a non-fiction book with valuable insights or information."
]

for text in texts:
    result = extractor.extract(text, schema, include_confidence=True)
    print(result)