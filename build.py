import json,re,random,csv
D='/tmp/CS-IF/dataset/'
cs=json.load(open(D+'csif_hindi_english_cs.json'))
ex=set(json.load(open(D+'paper_excluded_ids.json')));v=set(json.load(open(D+'verified_ids.json')))
pool=[x for x in cs if x['turn_depth']==1 and x['expected_output_language']=='en' and x['id'] in v and x['id'] not in ex]
quoted=lambda x:any(c['type'].startswith(('required','last_line')) for c in x['constraints'])
random.seed(42)
a=[x for x in pool if quoted(x)];b=[x for x in pool if not quoted(x)]
pick=random.sample(a,30)+random.sample(b,30)
A=pick[:15]+pick[30:45];B=pick[15:30]+pick[45:]
for s in (A,B): random.shuffle(s)
rows=[{'id':x['id'],'set':n,'has_english_phrase_to_copy':'yes' if quoted(x) else 'no','prompt':x['turns'][0]['text']} for n,s in (('A',A),('B',B)) for x in s]
with open('prompts_60.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
form='''// Paste into script.google.com, press Run on makeForms, then allow access.
const SETS = %s;
const CHOICES = ['English','Hindi','Hindi and English mixed (Hinglish)','Any of these is fine'];
function makeForms() {
  for (const name in SETS) {
    const form = FormApp.create('Which reply language would you want? Set ' + name);
    form.setDescription('Imagine you typed each message into an AI chatbot. Which language would you want the reply in? There are no right answers. Takes about 10 minutes. Voluntary and anonymous: we do not collect your name or email, and you can stop at any time.');
    form.setCollectEmail(false);
    form.addMultipleChoiceItem().setTitle('Do you regularly type in mixed Hindi and English?').setChoiceValues(['Yes','Sometimes','No']).setRequired(true);
    for (const [id, text] of SETS[name]) {
      form.addMultipleChoiceItem().setTitle(text).setHelpText(id).setChoiceValues(CHOICES).setRequired(true);
    }
    Logger.log(name + ' share: ' + form.getPublishedUrl());
    Logger.log(name + ' edit:  ' + form.getEditUrl());
  }
}
'''%json.dumps({n:[[r['id'],r['prompt']] for r in rows if r['set']==n] for n in 'AB'},ensure_ascii=False,indent=1)
open('make_rating_forms.js','w',encoding='utf-8').write(form)
print(len(pool),len(a),len(b),len(rows))
