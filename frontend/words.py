"""Texts of the website in Urdu and Roman Urdu. The English text is the key, so a missing line shows in English."""

from __future__ import annotations

import streamlit as st

LANGUAGES = {"English": "english", "اردو": "urdu", "Roman Urdu": "roman_urdu"}
INDEX = {"english": 0, "urdu": 1, "roman_urdu": 2}

WORDS: dict[str, tuple[str, str]] = {
    # Menu and sidebar
    "Ask a question": ("سوال پوچھیں", "Sawal poochein"),
    "Symptom check": ("علامات کی جانچ", "Alamaat ki jaanch"),
    "Understand my report": ("میری رپورٹ سمجھائیں", "Meri report samjhayein"),
    "Health diary": ("صحت کی ڈائری", "Sehat ki diary"),
    "Medicine reminder": ("دوا کی یاد دہانی", "Dawa ki yaad dehani"),
    "Find care nearby": ("قریبی علاج", "Qareebi ilaaj"),
    "Explore the brain": ("دماغ کو جانیں", "Dimagh ko janein"),
    "Safety log": ("حفاظتی ریکارڈ", "Hifazati record"),
    "Medicines": ("دوائیں", "Dawayein"),
    "My report": ("میری رپورٹ", "Meri report"),
    "Doctor visit": ("ڈاکٹر سے ملاقات", "Doctor se mulaqat"),
    "More": ("مزید", "Mazeed"),
    "Larger text": ("بڑا متن", "Bara text"),
    "The assistant is starting up. Please wait a minute and refresh the page.": (
        "سروس شروع ہو رہی ہے۔ ایک منٹ بعد صفحہ دوبارہ کھولیں۔", "Service shuru ho rahi hai. Ek minute baad page dobara kholein."),
    "Log in or create an account": ("لاگ اِن کریں یا اکاؤنٹ بنائیں", "Login karein ya account banayein"),
    "Logged in as": ("لاگ اِن:", "Login:"),
    "Log out": ("لاگ آؤٹ", "Log out"),
    "Username": ("صارف نام", "Username"),
    "Password": ("پاس ورڈ", "Password"),
    "At least 8 characters": ("کم از کم 8 حروف", "Kam az kam 8 huroof"),
    "I am new here": ("نیا اکاؤنٹ بنانا ہے", "Naya account banana hai"),
    "Continue": ("جاری رکھیں", "Jari rakhein"),
    # Chat
    "What would you like to know?": ("آپ کیا جاننا چاہتے ہیں؟", "Aap kya janna chahte hain?"),
    "Answers come from WHO, NHS, MedlinePlus and NIH pages, with a link to each one. Write or speak in English, Urdu or Roman Urdu.": (
        "جوابات WHO، NHS، MedlinePlus اور NIH کے صفحات سے آتے ہیں، ہر ایک کے لنک کے ساتھ۔ انگریزی، اردو یا رومن اردو میں لکھیں یا بولیں۔",
        "Jawab WHO, NHS, MedlinePlus aur NIH ke pages se aate hain, har ek ke link ke sath. English, Urdu ya Roman Urdu mein likhein ya bolein."),
    "People often ask": ("لوگ اکثر پوچھتے ہیں", "Log aksar poochte hain"),
    "New chat": ("نئی گفتگو", "Nayi chat"),
    "Type your question here...": ("اپنا سوال یہاں لکھیں...", "Apna sawal yahan likhein..."),
    "Looking that up...": ("تلاش جاری ہے...", "Talash jari hai..."),
    "Sources": ("ذرائع", "Sources"),
    "You could also ask": ("آپ یہ بھی پوچھ سکتے ہیں", "Aap yeh bhi pooch sakte hain"),
    "Save chat as PDF": ("گفتگو PDF میں محفوظ کریں", "Chat PDF mein save karein"),
    "Thank you for telling us.": ("بتانے کا شکریہ۔", "Batane ka shukriya."),
    "Please check these numbers with a doctor, we could not find them in the sources:": (
        "یہ اعداد ہمیں ذرائع میں نہیں ملے، براہِ کرم ڈاکٹر سے تصدیق کریں:", "Yeh numbers hamein sources mein nahi mile, doctor se tasdeeq karein:"),
    "Your AI guide to understanding health. For diagnosis and treatment, your doctor knows best.": (
        "صحت کو سمجھنے میں آپ کا AI رہنما۔ تشخیص اور علاج کے لیے آپ کا ڈاکٹر ہی بہتر جانتا ہے۔",
        "Sehat ko samajhne mein aap ka AI rehnuma. Tashkhees aur ilaaj ke liye aap ka doctor hi behtar janta hai."),
    "Sorry, something went wrong on our side. Please try again in a moment.": (
        "معذرت، ہماری طرف سے مسئلہ ہوا۔ تھوڑی دیر بعد دوبارہ کوشش کریں۔", "Maazrat, hamari taraf se masla hua. Thori dair baad dobara koshish karein."),
    # Saved chats
    "Your chats": ("آپ کی گفتگو", "Aap ki chats"),
    "Chat settings": ("گفتگو کی ترتیبات", "Chat ki settings"),
    "Your chats disappear when you close this page.": ("صفحہ بند کرنے پر یہ گفتگو مٹ جاتی ہے۔", "Page band karne par yeh chats mit jati hain."),
    "Chats are saved for this browser, for 90 days. On a shared computer, delete them when you are done.": (
        "گفتگو اس براؤزر کے لیے 90 دن تک محفوظ رہتی ہے۔ مشترکہ کمپیوٹر پر کام ختم ہونے پر اسے حذف کر دیں۔",
        "Chats is browser ke liye 90 din tak save rehti hain. Kisi aur ka computer ho to kaam khatam hone par delete kar dein."),
    "Your questions will be listed here.": ("آپ کے سوال یہاں نظر آئیں گے۔", "Aap ke sawal yahan nazar aayenge."),
    "Chats are kept only until the server restarts. Save important ones as PDF.": (
        "گفتگو صرف سرور دوبارہ چلنے تک محفوظ رہتی ہے۔ ضروری گفتگو پی ڈی ایف میں محفوظ کر لیں۔",
        "Chats sirf server restart hone tak rehti hain. Zaroori chat PDF mein save kar lein."),
    "Link to this chat": ("اس گفتگو کا لنک", "Is chat ka link"),
    "Anyone who has the link can read this whole chat on any device, also what you add later.": (
        "جس کے پاس یہ لنک ہو وہ کسی بھی ڈیوائس پر پوری گفتگو پڑھ سکتا ہے، بعد میں لکھی گئی باتیں بھی۔",
        "Jis ke paas yeh link ho woh kisi bhi device par poori chat parh sakta hai, baad mein likhi gayi baatein bhi."),
    "Make the link": ("لنک بنائیں", "Link banayein"),
    "Switch the link off": ("لنک بند کریں", "Link band karein"),
    "This chat was opened from a link. New questions are saved in your own copy.": (
        "یہ گفتگو ایک لنک سے کھلی ہے۔ نئے سوال آپ کی اپنی نقل میں محفوظ ہوں گے۔", "Yeh chat ek link se khuli hai. Naye sawal aap ki apni copy mein save honge."),
    "This link does not work any more.": ("یہ لنک اب کام نہیں کرتا۔", "Yeh link ab kaam nahi karta."),
    "Save my chats": ("میری گفتگو محفوظ کریں", "Meri chats save karein"),
    "Names and phone numbers in your questions are hidden before saving.": (
        "محفوظ کرنے سے پہلے سوالات میں سے نام اور فون نمبر چھپا دیے جاتے ہیں۔", "Save karne se pehle sawalon mein se naam aur phone number chhupa diye jate hain."),
    "Your chats cannot be loaded right now.": ("ابھی گفتگو نہیں کھل سکتی۔", "Abhi chats nahi khul saktin."),
    "Delete this chat": ("یہ گفتگو مٹائیں", "Yeh chat mitayein"),
    "This chat could not be deleted. Please try again.": ("یہ گفتگو نہیں مٹ سکی۔ دوبارہ کوشش کریں۔", "Yeh chat delete na ho saki. Dobara koshish karein."),
    "Chat": ("گفتگو", "Chat"),
    "I want to delete all my chats": ("جی ہاں، میری تمام گفتگو مٹا دیں", "Ji haan, meri tamam chats mita dein"),
    "Delete all": ("سب مٹائیں", "Sab mitayein"),
    "This chat could not be saved.": ("یہ گفتگو محفوظ نہ ہو سکی۔", "Yeh chat save na ho saki."),
    # Voice
    "Speak instead of typing": ("لکھنے کے بجائے بولیں", "Likhne ke bajaye bolein"),
    "Press the microphone and speak in Urdu or English": ("مائیک دبائیں اور اردو یا انگریزی میں بولیں", "Mic dabayein aur Urdu ya English mein bolein"),
    "Your recording is sent to Google to turn it into text. Please leave out names and phone numbers.": (
        "آپ کی ریکارڈنگ متن بنانے کے لیے گوگل کو جاتی ہے۔ نام اور فون نمبر نہ بولیں۔", "Aap ki recording text banane ke liye Google ko jati hai. Naam aur phone number na bolein."),
    "Listening...": ("سن رہے ہیں...", "Sun rahe hain..."),
    "Sorry, we could not process the recording. Please try again or type instead.": (
        "معذرت، ریکارڈنگ سمجھ نہیں آئی۔ دوبارہ کوشش کریں یا لکھ دیں۔", "Maazrat, recording samajh nahi aayi. Dobara koshish karein ya likh dein."),
    "We could not hear any words. Record again, or type what you wanted to say.": (
        "کوئی لفظ سنائی نہیں دیا۔ دوبارہ ریکارڈ کریں یا لکھ دیں۔", "Koi lafz sunai nahi diya. Dobara record karein ya likh dein."),
    "This is what we heard. Correct it if needed.": ("ہم نے یہ سنا۔ غلطی ہو تو درست کریں۔", "Hum ne yeh suna. Ghalti ho to theek karein."),
    "Send": ("بھیجیں", "Bhejein"),
    "Use this": ("یہ استعمال کریں", "Yeh istemal karein"),
    "Cancel": ("رہنے دیں", "Rehne dein"),
    "If you speak, Google turns your voice into text.": (
        "اگر آپ بولیں تو گوگل آپ کی آواز کو تحریر میں بدلتا ہے۔", "Agar aap bolein to Google aap ki awaaz ko text mein badalta hai."),
    "Listen": ("سنیں", "Sunein"),
    "The text is sent to Microsoft's voice service.": ("متن مائیکروسافٹ کی آواز سروس کو جاتا ہے۔", "Text Microsoft ki awaaz service ko jata hai."),
    "Preparing the audio...": ("آواز تیار ہو رہی ہے...", "Awaaz tayyar ho rahi hai..."),
    "Audio is not available right now.": ("آواز ابھی دستیاب نہیں۔", "Awaaz abhi dastiyab nahi."),
    # Symptom check
    "Tell us what is bothering you. We will ask up to eight short questions, then write a summary you can show to a doctor.": (
        "اپنی تکلیف بتائیں۔ ہم زیادہ سے زیادہ آٹھ چھوٹے سوال پوچھیں گے، پھر ڈاکٹر کو دکھانے کے لیے خلاصہ لکھیں گے۔",
        "Apni takleef batayein. Hum zyada se zyada aath chhote sawal poochenge, phir doctor ko dikhane ke liye khulasa likhenge."),
    "If someone has a drooping face, weakness on one side, trouble speaking or breathing, or a seizure that will not stop, call 1122 or your local emergency number now.": (
        "اگر کسی کا منہ ٹیڑھا ہو جائے، جسم کے ایک طرف کمزوری ہو، بولنے یا سانس لینے میں دشواری ہو، یا دورہ نہ رکے تو فوراً 1122 پر کال کریں۔",
        "Agar kisi ka munh terha ho jaye, jism ke ek taraf kamzori ho, bolne ya saans lene mein dushwari ho, ya daura na ruke to fauran 1122 par call karein."),
    "Age": ("عمر", "Umar"),
    "Sex": ("جنس", "Jins"),
    "Choose": ("چنیں", "Chunein"),
    "Female": ("عورت", "Aurat"),
    "Male": ("مرد", "Mard"),
    "Prefer not to say": ("بتانا نہیں چاہتے", "Batana nahi chahte"),
    "What is the main problem?": ("سب سے بڑی تکلیف کیا ہے؟", "Sab se bari takleef kya hai?"),
    "For example: I have had headaches every morning for two weeks": (
        "مثلاً: دو ہفتے سے ہر صبح سر میں درد ہوتا ہے", "Maslan: do hafte se har subah sar mein dard hota hai"),
    "Your answers are sent to an AI service (Groq or Google) to write the questions. Please leave out names.": (
        "سوال لکھنے کے لیے آپ کے جوابات AI سروس (Groq یا Google) کو جاتے ہیں۔ نام نہ لکھیں۔",
        "Sawal likhne ke liye aap ke jawab AI service (Groq ya Google) ko jate hain. Naam na likhein."),
    "Start": ("شروع کریں", "Shuru karein"),
    "Please fill in the age, sex and main problem first.": ("پہلے عمر، جنس اور تکلیف لکھیں۔", "Pehle umar, jins aur takleef likhein."),
    "One moment...": ("ایک لمحہ...", "Ek lamha..."),
    "Question {n} of up to {all}": ("سوال {n}، زیادہ سے زیادہ {all}", "Sawal {n}, zyada se zyada {all}"),
    "Or type your own answer...": ("یا اپنا جواب لکھیں...", "Ya apna jawab likhein..."),
    "Skip to the summary": ("سیدھا خلاصہ دکھائیں", "Seedha khulasa dikhayein"),
    "Only continue if this is not happening now.": ("صرف تب آگے بڑھیں جب ابھی ایسا نہ ہو رہا ہو۔", "Sirf tab aage barhein jab abhi aisa na ho raha ho."),
    "It is not happening now, continue": ("ابھی ایسا نہیں ہو رہا، آگے بڑھیں", "Abhi aisa nahi ho raha, aage barhein"),
    "Start over": ("نئے سرے سے شروع کریں", "Naye siray se shuru karein"),
    "Start again": ("دوبارہ شروع کریں", "Dobara shuru karein"),
    "Your answers": ("آپ کے جوابات", "Aap ke jawab"),
    "Download as PDF for your doctor": ("ڈاکٹر کے لیے PDF محفوظ کریں", "Doctor ke liye PDF save karein"),
    "Download as text": ("سادہ متن محفوظ کریں", "Sada text save karein"),
    "Sorry, we could not continue just now. Your answers are saved.": (
        "معذرت، ابھی آگے نہیں بڑھ سکے۔ آپ کے جوابات محفوظ ہیں۔", "Maazrat, abhi aage nahi barh sake. Aap ke jawab mehfooz hain."),
    "Try again": ("دوبارہ کوشش کریں", "Dobara koshish karein"),
    # Report
    "Upload a blood test, scan report or discharge letter and we will explain it in simple words.": (
        "خون کا ٹیسٹ، اسکین رپورٹ یا ڈسچارج لیٹر دیں، ہم آسان لفظوں میں سمجھائیں گے۔", "Khoon ka test, scan report ya discharge letter dein, hum asaan lafzon mein samjhayenge."),
    "Explain it in": ("کس زبان میں سمجھائیں", "Kis zaban mein samjhayein"),
    "Report (PDF or photo, up to 8 MB)": ("رپورٹ (PDF یا تصویر، 8 MB تک)", "Report (PDF ya photo, 8 MB tak)"),
    "With a PDF, names, ID numbers, phone numbers and addresses are hidden before the text is sent to Google's AI service.": (
        "PDF میں سے نام، شناختی نمبر، فون اور پتے چھپا کر متن گوگل کی AI سروس کو بھیجا جاتا ہے۔", "PDF mein se naam, ID number, phone aur pate chhupa kar text Google ki AI service ko bheja jata hai."),
    "I agree to send this photo to Google's AI service. We cannot hide names in a photo, so please cover them first.": (
        "میں یہ تصویر گوگل کی AI سروس کو بھیجنے پر راضی ہوں۔ تصویر میں نام ہم نہیں چھپا سکتے، پہلے خود ڈھانپ لیں۔",
        "Main yeh photo Google ki AI service ko bhejne par razi hoon. Photo mein naam hum nahi chhupa sakte, pehle khud dhaanp lein."),
    "Explain my report": ("میری رپورٹ سمجھائیں", "Meri report samjhayein"),
    "Reading your report...": ("رپورٹ پڑھی جا رہی ہے...", "Report parhi ja rahi hai..."),
    "Sorry, we could not explain this report just now. Please try again in a moment.": (
        "معذرت، ابھی رپورٹ نہیں سمجھا سکے۔ تھوڑی دیر بعد کوشش کریں۔", "Maazrat, abhi report nahi samjha sake. Thori dair baad koshish karein."),
    "Please contact a doctor today.": ("آج ہی ڈاکٹر سے رابطہ کریں۔", "Aaj hi doctor se raabta karein."),
    "Low": ("کم", "Kam"), "Normal": ("نارمل", "Normal"), "High": ("زیادہ", "Zyada"), "Ask your doctor": ("ڈاکٹر سے پوچھیں", "Doctor se poochein"),
    "normal": ("نارمل", "normal"),
    "Questions for your doctor": ("ڈاکٹر سے پوچھنے والے سوالات", "Doctor se poochne wale sawal"),
    "{n} private details were hidden before the report was read.": (
        "رپورٹ پڑھنے سے پہلے {n} ذاتی معلومات چھپائی گئیں۔", "Report parhne se pehle {n} zaati maloomat chhupayi gayin."),
    "This explains the report in general terms. Only your doctor can say what it means for you.": (
        "یہ رپورٹ کی عام وضاحت ہے۔ آپ کے لیے اس کا مطلب صرف آپ کا ڈاکٹر بتا سکتا ہے۔", "Yeh report ki aam wazahat hai. Aap ke liye is ka matlab sirf aap ka doctor bata sakta hai."),
    "Download as PDF": ("PDF محفوظ کریں", "PDF save karein"),
    # Diary
    "Write down each time a symptom happens. A doctor can see much more from dates and numbers than from memory.": (
        "جب بھی تکلیف ہو یہاں لکھ لیں۔ تاریخوں اور نمبروں سے ڈاکٹر کو یادداشت کے مقابلے میں بہت زیادہ پتا چلتا ہے۔",
        "Jab bhi takleef ho yahan likh lein. Tareekhon aur numbers se doctor ko yaad-dasht ke muqable mein bohat zyada pata chalta hai."),
    "Log in from the menu to keep a diary. Only you can open it.": (
        "ڈائری رکھنے کے لیے مینو سے لاگ اِن کریں۔ اسے صرف آپ کھول سکتے ہیں۔", "Diary rakhne ke liye menu se login karein. Isay sirf aap khol sakte hain."),
    "What happened?": ("کیا ہوا؟", "Kya hua?"),
    "Day": ("دن", "Din"), "Time": ("وقت", "Waqt"),
    "How bad was it? 1 is mild, 10 is the worst": ("کتنی شدت تھی؟ 1 ہلکی، 10 سب سے زیادہ", "Kitni shiddat thi? 1 halki, 10 sab se zyada"),
    "How many minutes did it last? (optional)": ("کتنے منٹ رہی؟ (ضروری نہیں)", "Kitne minute rahi? (zaroori nahi)"),
    "Note (optional)": ("نوٹ (ضروری نہیں)", "Note (zaroori nahi)"),
    "For example: after a bad night's sleep": ("مثلاً: رات نیند پوری نہیں ہوئی", "Maslan: raat neend poori nahi hui"),
    "Add to my diary": ("ڈائری میں لکھیں", "Diary mein likhein"),
    "The diary cannot be reached right now.": ("ڈائری ابھی نہیں کھل سکتی۔", "Diary abhi nahi khul sakti."),
    "This could not be saved.": ("یہ محفوظ نہ ہو سکا۔", "Yeh save na ho saka."),
    "Your diary is empty. Add the first entry above.": ("ڈائری خالی ہے۔ اوپر پہلا اندراج کریں۔", "Diary khali hai. Upar pehla indraaj karein."),
    "Show": ("دکھائیں", "Dikhayein"),
    "Everything": ("سب کچھ", "Sab kuch"),
    "Worst level each day": ("ہر دن کی سب سے زیادہ شدت", "Har din ki sab se zyada shiddat"),
    "Entries": ("اندراج", "Indraaj"),
    "minutes": ("منٹ", "minute"),
    "Delete": ("مٹائیں", "Mitayein"),
    "I want to delete my whole diary": ("جی ہاں، پوری ڈائری مٹا دیں", "Ji haan, poori diary mita dein"),
    "The diary only records. It does not judge your health. A seizure longer than 5 minutes, or thoughts of harming yourself, need help now: call 1122.": (
        "ڈائری صرف ریکارڈ رکھتی ہے، صحت کا فیصلہ نہیں کرتی۔ 5 منٹ سے لمبا دورہ یا خود کو نقصان پہنچانے کے خیالات ہوں تو فوراً 1122 پر کال کریں۔",
        "Diary sirf record rakhti hai, sehat ka faisla nahi karti. 5 minute se lamba daura ya khud ko nuqsan pohanchane ke khayalat hon to fauran 1122 par call karein."),
    "Headache": ("سر درد", "Sar dard"), "Seizure": ("دورہ (مرگی)", "Daura (mirgi)"), "Low mood": ("اداسی", "Udaasi"),
    "Anxiety": ("گھبراہٹ", "Ghabrahat"), "Tremor": ("کپکپی", "Kapkapi"), "Dizziness": ("چکر", "Chakkar"),
    "Nausea or vomiting": ("متلی یا الٹی", "Matli ya ulti"), "Pain": ("درد", "Dard"), "Tiredness": ("تھکاوٹ", "Thakawat"),
    "Poor sleep": ("نیند کی خرابی", "Neend ki kharabi"), "Something else": ("کچھ اور", "Kuch aur"),
    # Reminder
    "Copy the details from your doctor's prescription. You get a calendar file, and your phone does the reminding.": (
        "ڈاکٹر کے نسخے سے تفصیل لکھیں۔ آپ کو کیلنڈر فائل ملے گی اور فون خود یاد دلائے گا۔", "Doctor ke nuskhe se tafseel likhein. Aap ko calendar file milegi aur phone khud yaad dilayega."),
    "We do not check the medicine, the dose or the times. Follow your prescription, and ask your doctor or pharmacist if anything is unclear or if you miss a dose.": (
        "ہم دوا، خوراک یا وقت کی جانچ نہیں کرتے۔ نسخے پر عمل کریں۔ کچھ سمجھ نہ آئے یا خوراک رہ جائے تو ڈاکٹر یا فارماسسٹ سے پوچھیں۔",
        "Hum dawa, khuraak ya waqt ki jaanch nahi karte. Nuskhe par amal karein. Kuch samajh na aaye ya khuraak reh jaye to doctor ya pharmacist se poochein."),
    "Medicine, as written on the prescription": ("دوا کا نام، جیسے نسخے پر لکھا ہے", "Dawa ka naam, jaise nuskhe par likha hai"),
    "For example: after food": ("مثلاً: کھانے کے بعد", "Maslan: khane ke baad"),
    "First day": ("پہلا دن", "Pehla din"),
    "For how many days": ("کتنے دن", "Kitne din"),
    "Times a day": ("دن میں کتنی بار", "Din mein kitni baar"),
    "Only on some days of the week? Leave this empty for every day.": ("صرف ہفتے کے کچھ دن؟ روزانہ کے لیے خالی چھوڑیں۔", "Sirf hafte ke kuch din? Rozana ke liye khali chhorein."),
    "Type the medicine's name to get the file.": ("فائل کے لیے دوا کا نام لکھیں۔", "File ke liye dawa ka naam likhein."),
    "Two of the times are the same. Please change one.": ("دو اوقات ایک جیسے ہیں۔ ایک بدلیں۔", "Do waqt ek jaise hain. Ek badlein."),
    "None of the chosen days fall in this period.": ("چنے ہوئے دن اس مدت میں نہیں آتے۔", "Chune hue din is muddat mein nahi aate."),
    "every day": ("روزانہ", "rozana"),
    "Download the reminder": ("یاد دہانی محفوظ کریں", "Yaad dehani save karein"),
    "Open the file on your phone and add it to your calendar. Then open one reminder there and check that its alert is on, because some calendar apps use their own alert setting. We do not save what you typed.": (
        "فائل فون پر کھول کر کیلنڈر میں شامل کریں۔ پھر ایک یاد دہانی کھول کر دیکھیں کہ الارم آن ہے، کیونکہ کچھ کیلنڈر اپنی ترتیب استعمال کرتے ہیں۔ آپ کی لکھی ہوئی بات ہم محفوظ نہیں کرتے۔",
        "File phone par khol kar calendar mein shamil karein. Phir ek yaad dehani khol kar dekhein ke alarm on hai, kyunke kuch calendar apni setting istemal karte hain. Aap ki likhi hui baat hum save nahi karte."),
    "Monday": ("پیر", "Peer"), "Tuesday": ("منگل", "Mangal"), "Wednesday": ("بدھ", "Budh"), "Thursday": ("جمعرات", "Jumerat"),
    "Friday": ("جمعہ", "Juma"), "Saturday": ("ہفتہ", "Hafta"), "Sunday": ("اتوار", "Itwaar"),
    # Nearby care
    "In an emergency, do not search. Call 1122 (Pakistan) or your local emergency number now.": (
        "ایمرجنسی میں تلاش نہ کریں۔ فوراً 1122 پر کال کریں۔", "Emergency mein talash na karein. Fauran 1122 par call karein."),
    "Call 1122": ("1122 پر کال کریں", "1122 par call karein"),
    "What do you need?": ("آپ کو کیا چاہیے؟", "Aap ko kya chahiye?"),
    "Hospital with an emergency department": ("ایمرجنسی والا ہسپتال", "Emergency wala hospital"),
    "Neurologist (brain and nerves)": ("نیورولوجسٹ (دماغ اور اعصاب)", "Neurologist (dimagh aur aasaab)"),
    "Oncologist (cancer)": ("آنکولوجسٹ (کینسر)", "Oncologist (cancer)"),
    "Psychiatrist or mental health clinic": ("ماہرِ نفسیات", "Maahir-e-nafsiyat"),
    "Pharmacy": ("فارمیسی", "Pharmacy"),
    "City or area (optional)": ("شہر یا علاقہ (ضروری نہیں)", "Shehar ya ilaqa (zaroori nahi)"),
    "For example: Gulberg, Lahore": ("مثلاً: گلبرگ، لاہور", "Maslan: Gulberg, Lahore"),
    "Search on Google Maps": ("گوگل میپس پر تلاش کریں", "Google Maps par talash karein"),
    "The list comes from OpenStreetMap and Google Maps. We have not checked these places, so call before you go.": (
        "یہ فہرست OpenStreetMap اور گوگل میپس کی ہے۔ ہم نے ان جگہوں کی جانچ نہیں کی، جانے سے پہلے فون کر لیں۔",
        "Yeh list OpenStreetMap aur Google Maps ki hai. Hum ne in jaghon ki jaanch nahi ki, jane se pehle phone kar lein."),
    "Use my location": ("میری لوکیشن استعمال کریں", "Meri location istemal karein"),
    "Finding you...": ("تلاش جاری ہے...", "Location dekh rahe hain..."),
    "Looking for places near you...": ("آپ کے قریب جگہیں تلاش ہو رہی ہیں...", "Aap ke qareeb jaghein dhoond rahe hain..."),
    "Close to you": ("آپ کے قریب", "Aap ke qareeb"),
    "Hospitals close to you": ("آپ کے قریب ہسپتال", "Aap ke qareeb hospital"),
    "Directions": ("راستہ", "Rasta"),
    "Not every hospital here has an emergency department. Call and ask before you go.": (
        "ان میں سے ہر ہسپتال میں ایمرجنسی نہیں ہوتی۔ جانے سے پہلے فون کر کے پوچھ لیں۔", "In mein se har hospital mein emergency nahi hoti. Jane se pehle phone kar ke pooch lein."),
    "emergency department listed": ("ایمرجنسی درج ہے", "emergency darj hai"),
    "Your browser will ask for permission. Your position, rounded to about 100 metres, is sent to OpenStreetMap for this search. We do not save it.": (
        "براؤزر اجازت مانگے گا۔ آپ کی لوکیشن (تقریباً 100 میٹر تک) صرف اس تلاش کے لیے OpenStreetMap کو جاتی ہے۔ ہم اسے محفوظ نہیں کرتے۔",
        "Browser ijazat mangega. Aap ki location (taqreeban 100 meter tak) sirf is talash ke liye OpenStreetMap ko jati hai. Hum isay save nahi karte."),
    "Your browser did not allow it. Allow location for this site in the browser settings, or write your area below.": (
        "براؤزر نے اجازت نہیں دی۔ براؤزر کی سیٹنگ میں اس سائٹ کو لوکیشن کی اجازت دیں، یا نیچے اپنا علاقہ لکھیں۔",
        "Browser ne ijazat nahi di. Browser ki setting mein is site ko location ki ijazat dein, ya neeche apna ilaqa likhein."),
    "Your device could not find your position. Turn location on, or write your area below.": (
        "آپ کی لوکیشن نہیں ملی۔ فون کی لوکیشن آن کریں، یا نیچے اپنا علاقہ لکھیں۔", "Aap ki location nahi mili. Phone ki location on karein, ya neeche apna ilaqa likhein."),
    "Your position is only approximate, so the distances may be wrong. A phone with GPS is more exact.": (
        "آپ کی لوکیشن اندازاً ہے، اس لیے فاصلے غلط ہو سکتے ہیں۔ GPS والا فون زیادہ درست ہے۔",
        "Aap ki location andazan hai, is liye faasle ghalat ho sakte hain. GPS wala phone zyada durust hai."),
    "The list of places is not available right now. Please use Google Maps below.": (
        "فہرست اس وقت دستیاب نہیں۔ نیچے گوگل میپس استعمال کریں۔", "List is waqt dastiyab nahi. Neeche Google Maps istemal karein."),
    "The free map shows nothing within 25 km. Please use Google Maps below.": (
        "مفت نقشے میں 25 کلومیٹر تک کچھ نہیں ملا۔ نیچے گوگل میپس استعمال کریں۔", "Muft naqshe mein 25 km tak kuch nahi mila. Neeche Google Maps istemal karein."),
    "The free map knows only a few specialists. Google Maps below shows more, or call a hospital and ask if they have one.": (
        "مفت نقشے میں ماہر ڈاکٹر کم درج ہیں۔ نیچے گوگل میپس زیادہ دکھاتا ہے، یا ہسپتال فون کر کے پوچھ لیں۔",
        "Muft naqshe mein specialist kam darj hain. Neeche Google Maps zyada dikhata hai, ya hospital phone kar ke pooch lein."),
    # Account, recovery code and family
    "Me": ("میں خود", "Main khud"),
    "Your recovery code": ("آپ کا ریکوری کوڈ", "Aap ka recovery code"),
    "Write it down or take a photo. It is the only way back if you forget your password, and we show it only once.": (
        "اسے لکھ لیں یا تصویر لے لیں۔ پاس ورڈ بھولنے پر واپسی کا یہی واحد راستہ ہے، اور ہم اسے صرف ایک بار دکھاتے ہیں۔",
        "Ise likh lein ya tasveer le lein. Password bhoolne par wapsi ka yehi wahid raasta hai, aur hum ise sirf ek baar dikhate hain."),
    "Save as a file": ("فائل میں محفوظ کریں", "File mein mehfooz karein"),
    "I have saved it": ("میں نے محفوظ کر لیا", "Main ne mehfooz kar liya"),
    "Your family list cannot be loaded right now.": ("آپ کے گھر والوں کی فہرست اس وقت نہیں کھل رہی۔", "Aap ke ghar walon ki list is waqt nahi khul rahi."),
    "Who is this for?": ("یہ کس کے لیے ہے؟", "Yeh kis ke liye hai?"),
    "Family": ("گھر والے", "Ghar wale"),
    "Each person has their own chats, diary and reports.": ("ہر فرد کی چیٹس، ڈائری اور رپورٹیں الگ ہیں۔", "Har fard ki chats, diary aur reports alag hain."),
    "Name, for example Ammi": ("نام، مثلاً امی", "Naam, maslan Ammi"),
    "Add a person": ("فرد شامل کریں", "Fard shamil karein"),
    "This person could not be added. An account can have up to 8 people.": (
        "یہ فرد شامل نہیں ہو سکا۔ ایک اکاؤنٹ میں زیادہ سے زیادہ 8 افراد ہو سکتے ہیں۔",
        "Yeh fard shamil nahi ho saka. Ek account mein zyada se zyada 8 afraad ho sakte hain."),
    "I want to delete {name} with all chats, diary and reports": (
        "میں {name} کو تمام چیٹس، ڈائری اور رپورٹوں سمیت حذف کرنا چاہتا/چاہتی ہوں", "Main {name} ko tamam chats, diary aur reports samait delete karna chahta/chahti hoon"),
    "Delete this person": ("اس فرد کو حذف کریں", "Is fard ko delete karein"),
    "Account settings": ("اکاؤنٹ کی ترتیبات", "Account ki settings"),
    "Your password": ("آپ کا پاس ورڈ", "Aap ka password"),
    "Make a new recovery code": ("نیا ریکوری کوڈ بنائیں", "Naya recovery code banayein"),
    "I want to delete my account and everything in it": (
        "میں اپنا اکاؤنٹ اور اس کی ہر چیز حذف کرنا چاہتا/چاہتی ہوں", "Main apna account aur us ki har cheez delete karna chahta/chahti hoon"),
    "Delete my account": ("میرا اکاؤنٹ حذف کریں", "Mera account delete karein"),
    "Please tick the box first.": ("پہلے خانے پر نشان لگائیں۔", "Pehle khane par nishan lagayein."),
    "Forgot your password?": ("پاس ورڈ بھول گئے؟", "Password bhool gaye?"),
    "Recovery code": ("ریکوری کوڈ", "Recovery code"),
    "New password": ("نیا پاس ورڈ", "Naya password"),
    "Set the new password": ("نیا پاس ورڈ لگائیں", "Naya password lagayein"),
    "Without the recovery code we cannot open the account, because we do not have your email or phone number.": (
        "ریکوری کوڈ کے بغیر ہم اکاؤنٹ نہیں کھول سکتے، کیونکہ ہمارے پاس آپ کا ای میل یا فون نمبر نہیں ہے۔",
        "Recovery code ke baghair hum account nahi khol sakte, kyunke hamare paas aap ka email ya phone number nahi hai."),
    "The server is not available right now.": ("سرور اس وقت دستیاب نہیں ہے۔", "Server is waqt dastyab nahi hai."),
    "Please check the username and password.": ("یوزر نیم اور پاس ورڈ دوبارہ دیکھیں۔", "Username aur password dobara dekhein."),
    "Wrong username or password.": ("یوزر نیم یا پاس ورڈ غلط ہے۔", "Username ya password ghalat hai."),
    "That username is taken.": ("یہ یوزر نیم پہلے سے لیا جا چکا ہے۔", "Yeh username pehle se liya ja chuka hai."),
    "The password needs at least 8 characters.": ("پاس ورڈ میں کم از کم 8 حروف ہونے چاہئیں۔", "Password mein kam az kam 8 huroof hone chahiye."),
    "The username and the recovery code do not match.": ("یوزر نیم اور ریکوری کوڈ آپس میں نہیں ملتے۔", "Username aur recovery code aapas mein nahi milte."),
    "Use 3 to 32 letters, numbers, dots, dashes or underscores for the username.": (
        "یوزر نیم میں 3 سے 32 انگریزی حروف، ہندسے، نقطے یا ڈیش استعمال کریں۔", "Username mein 3 se 32 huroof, numbers, dots ya dash istemal karein."),
    "Too many attempts. Please wait a few minutes.": ("بہت زیادہ کوششیں ہو گئیں۔ چند منٹ انتظار کریں۔", "Bohat zyada koshishein ho gayin. Chand minute intezar karein."),
    "Saved data cannot be reached right now.": ("محفوظ معلومات اس وقت نہیں کھل رہیں۔", "Mehfooz maloomat is waqt nahi khul rahi."),
    # Saved reports and comparison
    "Your saved reports cannot be loaded right now.": ("آپ کی محفوظ رپورٹیں اس وقت نہیں کھل رہیں۔", "Aap ki mehfooz reports is waqt nahi khul rahi."),
    "Without an account this is kept only until you close the page.": (
        "اکاؤنٹ کے بغیر یہ صرف صفحہ بند کرنے تک محفوظ رہتا ہے۔", "Account ke baghair yeh sirf page band karne tak mehfooz rehta hai."),
    "Save this report to compare it with another one": ("دوسری رپورٹ سے موازنے کے لیے یہ رپورٹ محفوظ کریں", "Doosri report se muqable ke liye yeh report mehfooz karein"),
    "Date on the report": ("رپورٹ پر لکھی تاریخ", "Report par likhi tareekh"),
    "Name (optional)": ("نام (اختیاری)", "Naam (ikhtiyari)"),
    "For example: blood test": ("مثلاً: خون کا ٹیسٹ", "Maslan: khoon ka test"),
    "Save this report": ("یہ رپورٹ محفوظ کریں", "Yeh report mehfooz karein"),
    "This report is saved. Save another one to compare them below.": (
        "یہ رپورٹ محفوظ ہو گئی۔ نیچے موازنے کے لیے ایک اور رپورٹ محفوظ کریں۔", "Yeh report mehfooz ho gayi. Neeche muqable ke liye ek aur report mehfooz karein."),
    "Compare two reports": ("دو رپورٹوں کا موازنہ", "Do reports ka muqabla"),
    "You have one saved report. Save a second one to compare them.": (
        "آپ کی ایک رپورٹ محفوظ ہے۔ موازنے کے لیے دوسری بھی محفوظ کریں۔", "Aap ki ek report mehfooz hai. Muqable ke liye doosri bhi mehfooz karein."),
    "Old report": ("پرانی رپورٹ", "Purani report"),
    "New report": ("نئی رپورٹ", "Nayi report"),
    "Choose two different reports.": ("دو الگ رپورٹیں چنیں۔", "Do alag reports chunein."),
    "Saved reports": ("محفوظ رپورٹیں", "Mehfooz reports"),
    "These two reports have no test in common.": ("ان دونوں رپورٹوں میں کوئی ٹیسٹ مشترک نہیں ہے۔", "In dono reports mein koi test mushtarak nahi hai."),
    "Higher than before": ("پہلے سے زیادہ", "Pehle se zyada"),
    "Lower than before": ("پہلے سے کم", "Pehle se kam"),
    "No change": ("کوئی فرق نہیں", "Koi farq nahi"),
    "Cannot be compared": ("موازنہ ممکن نہیں", "Muqabla mumkin nahi"),
    "Before": ("پہلے", "Pehle"),
    "Now": ("اب", "Ab"),
    "Only in the old report": ("صرف پرانی رپورٹ میں", "Sirf purani report mein"),
    "Only in the new report": ("صرف نئی رپورٹ میں", "Sirf nayi report mein"),
    "Higher or lower is not the same as better or worse, and laboratories can differ. Ask your doctor what the change means.": (
        "زیادہ یا کم ہونے کا مطلب بہتر یا بدتر ہونا نہیں، اور ہر لیب کے نتائج میں فرق ہو سکتا ہے۔ تبدیلی کا مطلب ڈاکٹر سے پوچھیں۔",
        "Zyada ya kam hone ka matlab behtar ya badtar hona nahi, aur har lab ke nataij mein farq ho sakta hai. Tabdeeli ka matlab doctor se poochein."),
    # Medicine information
    "Medicine information": ("دوا کی معلومات", "Dawa ki maloomat"),
    "Write the name on the box. We read the official medicine label and explain it in simple words.": (
        "ڈبے پر لکھا نام لکھیں۔ ہم دوا کا سرکاری لیبل پڑھ کر آسان الفاظ میں سمجھاتے ہیں۔",
        "Dabbe par likha naam likhein. Hum dawa ka sarkari label parh kar aasan alfaaz mein samjhate hain."),
    "Took too much, or swelling of the face or trouble breathing after a medicine? Call 1122 now.": (
        "دوا زیادہ کھا لی، یا دوا کے بعد چہرے پر سوجن یا سانس میں تکلیف ہے؟ فوراً 1122 پر کال کریں۔",
        "Dawa zyada kha li, ya dawa ke baad chehre par soojan ya saans mein takleef hai? Fauran 1122 par call karein."),
    "Name of the medicine, in English letters": ("دوا کا نام، انگریزی حروف میں", "Dawa ka naam, English huroof mein"),
    "Look it up": ("تلاش کریں", "Talash karein"),
    "Only the name of the medicine is sent, to US government health services and to an AI service. Do not write your own name here.": (
        "صرف دوا کا نام امریکی حکومت کی صحت کی سروسز اور ایک اے آئی سروس کو بھیجا جاتا ہے۔ یہاں اپنا نام نہ لکھیں۔",
        "Sirf dawa ka naam America ki sarkari health services aur ek AI service ko bheja jata hai. Yahan apna naam na likhein."),
    "Reading the official label...": ("سرکاری لیبل پڑھا جا رہا ہے...", "Sarkari label parha ja raha hai..."),
    "The medicine service does not answer right now. Please try again in a moment.": (
        "دوا کی سروس اس وقت جواب نہیں دے رہی۔ تھوڑی دیر بعد دوبارہ کوشش کریں۔", "Dawa ki service is waqt jawab nahi de rahi. Thori der baad dobara koshish karein."),
    "We do not know this name. Do you mean one of these? Compare the spelling with your box.": (
        "ہمیں یہ نام نہیں ملا۔ کیا آپ کا مطلب ان میں سے کوئی ہے؟ ہجے اپنے ڈبے سے ملائیں۔",
        "Hamein yeh naam nahi mila. Kya aap ka matlab in mein se koi hai? Spelling apne dabbe se milayein."),
    "We found no official label for this name. Try the generic name, in small print on the box, or ask a pharmacist.": (
        "اس نام کا سرکاری لیبل نہیں ملا۔ ڈبے پر باریک لکھا جنیرک نام لکھ کر دیکھیں، یا فارماسسٹ سے پوچھیں۔",
        "Is naam ka sarkari label nahi mila. Dabbe par bareek likha generic naam likh kar dekhein, ya pharmacist se poochein."),
    "Check that this is the generic name printed on your box. The same brand name can be another medicine in another country.": (
        "دیکھ لیں کہ آپ کے ڈبے پر یہی جنیرک نام لکھا ہے۔ ایک ہی برانڈ نام دوسرے ملک میں کوئی اور دوا ہو سکتا ہے۔",
        "Dekh lein ke aap ke dabbe par yehi generic naam likha hai. Ek hi brand naam doosre mulk mein koi aur dawa ho sakta hai."),
    "An AI put the label into simple words, so there can be mistakes. The official label counts.": (
        "لیبل کو آسان الفاظ میں اے آئی نے لکھا ہے، اس لیے غلطی ہو سکتی ہے۔ اصل بات سرکاری لیبل کی ہے۔",
        "Label ko aasan alfaaz mein AI ne likha hai, is liye ghalti ho sakti hai. Asal baat sarkari label ki hai."),
    "What it is used for": ("یہ کس کام آتی ہے", "Yeh kis kaam aati hai"),
    "Get medical help at once if you have": ("یہ ہو تو فوراً ڈاکٹر یا ہسپتال جائیں", "Yeh ho to fauran doctor ya hospital jayein"),
    "Tell your doctor first about": ("ڈاکٹر کو پہلے یہ بتائیں", "Doctor ko pehle yeh batayein"),
    "Common side effects": ("عام مضر اثرات", "Aam side effects"),
    "Official label at the US National Library of Medicine": ("سرکاری لیبل، امریکی نیشنل لائبریری آف میڈیسن", "Sarkari label, US National Library of Medicine"),
    "We do not show doses. Ask your doctor or pharmacist how much to take, and never start or stop a medicine because of this page.": (
        "ہم خوراک کی مقدار نہیں دکھاتے۔ مقدار ڈاکٹر یا فارماسسٹ سے پوچھیں، اور اس صفحے کی وجہ سے کوئی دوا شروع یا بند نہ کریں۔",
        "Hum dose nahi dikhate. Miqdaar doctor ya pharmacist se poochein, aur is page ki wajah se koi dawa shuru ya band na karein."),
    # Doctor visit
    "Prepare for a doctor visit": ("ڈاکٹر کے پاس جانے کی تیاری", "Doctor ke paas jane ki tayyari"),
    "A visit is short. Put everything important on one page and show it to the doctor.": (
        "ڈاکٹر کے پاس وقت کم ہوتا ہے۔ ہر ضروری بات ایک صفحے پر لائیں اور ڈاکٹر کو دکھائیں۔",
        "Doctor ke paas waqt kam hota hai. Har zaroori baat ek page par layein aur doctor ko dikhayein."),
    "Why are you going?": ("آپ کیوں جا رہے ہیں؟", "Aap kyun ja rahe hain?"),
    "For example: headaches are getting more frequent": ("مثلاً: سر درد بار بار ہونے لگا ہے", "Maslan: sar dard baar baar hone laga hai"),
    "What do you want to ask? One per line": ("آپ کیا پوچھنا چاہتے ہیں؟ ہر سطر میں ایک سوال", "Aap kya poochna chahte hain? Har line mein ek sawal"),
    "Medicines you take, one per line, as on the box": ("جو دوائیں آپ لیتے ہیں، ہر سطر میں ایک، جیسے ڈبے پر لکھی ہے", "Jo dawayein aap lete hain, har line mein ek, jaise dabbe par likhi hai"),
    "Allergies": ("الرجی", "Allergy"),
    "Add from this app": ("اس ایپ سے شامل کریں", "Is app se shamil karein"),
    "Leave out": ("شامل نہ کریں", "Shamil na karein"),
    "Last {n} days": ("پچھلے {n} دن", "Pichle {n} din"),
    "Log in to add your health diary.": ("صحت کی ڈائری شامل کرنے کے لیے لاگ ان کریں۔", "Sehat ki diary shamil karne ke liye log in karein."),
    "Do the symptom check first if you want its summary here.": (
        "یہاں علامات کا خلاصہ چاہیے تو پہلے علامات کی جانچ کریں۔", "Yahan alamaat ka khulasa chahiye to pehle alamaat ki jaanch karein."),
    "Reports (up to two)": ("رپورٹیں (زیادہ سے زیادہ دو)", "Reports (zyada se zyada do)"),
    "Reports you save on the page “My report” can be added here.": (
        "“میری رپورٹ” والے صفحے پر محفوظ کی گئی رپورٹیں یہاں شامل ہو سکتی ہیں۔",
        "“Meri report” wale page par mehfooz ki gayi reports yahan shamil ho sakti hain."),
    "Download the page for your doctor": ("ڈاکٹر کے لیے صفحہ ڈاؤن لوڈ کریں", "Doctor ke liye page download karein"),
    "The headings are in English for the doctor. What you write here is not saved.": (
        "سرخیاں ڈاکٹر کے لیے انگریزی میں ہیں۔ یہاں لکھی گئی باتیں محفوظ نہیں ہوتیں۔", "Headings doctor ke liye English mein hain. Yahan likhi gayi baatein mehfooz nahi hotin."),
    "Saved. You can add it on the page “Doctor visit”.": (
        "محفوظ ہو گیا۔ آپ اسے “ڈاکٹر سے ملاقات” والے صفحے پر شامل کر سکتے ہیں۔",
        "Mehfooz ho gaya. Aap ise “Doctor se mulaqat” wale page par shamil kar sakte hain."),
    "Keep this summary for the doctor visit": ("یہ خلاصہ ڈاکٹر کو دکھانے کے لیے محفوظ کریں", "Yeh khulasa doctor ko dikhane ke liye mehfooz karein"),
    # Phone icon
    "Put this on your phone": ("اسے اپنے فون پر لگائیں", "Ise apne phone par lagayein"),
    "**Android (Chrome):** open this page, tap ⋮ and then “Add to Home screen”.": (
        "**اینڈرائیڈ (کروم):** یہ صفحہ کھولیں، ⋮ دبائیں، پھر “Add to Home screen”۔", "**Android (Chrome):** yeh page kholein, ⋮ dabayein, phir “Add to Home screen”."),
    "**iPhone (Safari):** open this page, tap the share button and then “Add to Home Screen”.": (
        "**آئی فون (سفاری):** یہ صفحہ کھولیں، شیئر کا بٹن دبائیں، پھر “Add to Home Screen”۔", "**iPhone (Safari):** yeh page kholein, share ka button dabayein, phir “Add to Home Screen”."),
    "This is a shortcut to the website, so it needs the internet.": (
        "یہ ویب سائٹ کا شارٹ کٹ ہے، اس لیے انٹرنیٹ ضروری ہے۔", "Yeh website ka shortcut hai, is liye internet zaroori hai."),
}

SAMPLE_QUESTIONS = (
    ("What are the warning signs of a stroke?", "What are the symptoms of a brain tumour?", "How is epilepsy treated?",
     "What helps with depression?", "Why does chemotherapy cause nausea?"),
    ("فالج کی ابتدائی علامات کیا ہیں؟", "دماغ کی رسولی کی علامات کیا ہیں؟", "مرگی کا علاج کیسے ہوتا ہے؟",
     "ڈپریشن میں کیا چیز مدد دیتی ہے؟", "کیموتھراپی سے متلی کیوں ہوتی ہے؟"),
    ("Falij ki ibtidai alamaat kya hain?", "Dimagh ki rasoli ki alamaat kya hain?", "Mirgi ka ilaaj kaise hota hai?",
     "Depression mein kya cheez madad deti hai?", "Chemotherapy se matli kyun hoti hai?"),
)

# Answers are short; this asks for the long version. src/language.py must recognise each one.
MORE_DETAIL = ("Explain in more detail", "تفصیل سے بتائیں", "Tafseel se batayein")

# Follow-up questions, by the kind of passage the knowledge base has. {x} is the topic.
FOLLOW_UPS = {
    "symptoms": ("What are the symptoms of {x}?", "{x} کی علامات کیا ہیں؟", "{x} ki alamaat kya hain?"),
    "causes": ("What causes {x}?", "{x} کی وجہ کیا ہے؟", "{x} ki wajah kya hai?"),
    "treatment": ("How is {x} treated?", "{x} کا علاج کیسے ہوتا ہے؟", "{x} ka ilaaj kaise hota hai?"),
    "prevention": ("Can {x} be prevented?", "کیا {x} سے بچاؤ ممکن ہے؟", "Kya {x} se bachao mumkin hai?"),
    "exams and tests": ("Which tests are used for {x}?", "{x} کے لیے کون سے ٹیسٹ ہوتے ہیں؟", "{x} ke liye kaun se test hote hain?"),
    "outlook": ("What is the outlook for people with {x}?", "{x} کے مریضوں کا آگے کیا امکان ہوتا ہے؟", "{x} ke mareezon ka aage kya imkaan hota hai?"),
}


def lang() -> int:
    """0 English, 1 Urdu, 2 Roman Urdu: the language chosen in the sidebar."""
    return INDEX.get(st.session_state.get("ui_language", "english"), 0)


def t(text: str, **values: object) -> str:
    i = lang()
    if i and text in WORDS:
        text = WORDS[text][i - 1]
    return text.format(**values) if values else text
