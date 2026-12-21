import json
# import markdown2
import cmarkgfm
from cmarkgfm.cmark import Options

import paramparse


def copy_from_clipboard():
    try:
        import win32clipboard

        win32clipboard.OpenClipboard()
        in_txt = win32clipboard.GetClipboardData()
    except BaseException as e:
        print('GetClipboardData failed: {}'.format(e))
        win32clipboard.CloseClipboard()
        return None
    win32clipboard.CloseClipboard()
    return in_txt


class Params:
    cb = 1
    in_file = "C:/Users/Tommy/Downloads/temp.json"
    write_html = 0


def get_user_text(content):
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        composite_content = ""
        for msg_ in content:
            if msg_["type"] == "text":
                composite_content += msg_["text"] + "\n"
        return composite_content


def main():
    params = Params()
    paramparse.process(params)

    in_file = params.in_file

    if not in_file.endswith(".json"):
        in_file += ".json"

    if params.cb:
        in_txt = copy_from_clipboard()
        in_txt = in_txt.rstrip()
        print(f'saving json {in_file}')
        with open(in_file, "w", encoding="utf-8") as json_fid:
            json_fid.write(in_txt)

    print(f'loading json {in_file}')
    with open(in_file, "r", encoding="utf-8") as in_fid:
        data = json.load(in_fid)

    md_txt = ""
    note_start = '> [!NOTE]'
    green_start = '<span style="color: green;">'
    green_end = '</span>'

    blue_start = '<span style="color: blue;">'
    blue_end = '</span>'

    note_id = 0

    for msg in data["messages"]:
        content = msg['content']
        if msg["role"] == "user":
            note_id += 1
            md_txt += f"# Prompt {note_id}\n"
            user_text = get_user_text(content)
            # md_txt += f"{green_start}\n{user_text}\n{green_end}\n\n"
            user_text = user_text.replace("\n", "  \n> ")
            md_txt += f"{note_start}\n> {user_text}\n"

        elif msg["role"] == "assistant":
            for block in content:
                if block["type"] != "text":
                    continue
                txt = block["text"]
                md_txt += f"\n{txt}\n\n"
                try:
                    citations = block["citations"]
                except KeyError:
                    continue
                else:
                    for citation in citations:
                        cited_text = citation["cited_text"].replace("\n", " ")
                        url = citation["url"]
                        # md_txt += f"{blue_start}\n{cited_text}\n{blue_end}\n"
                        # md_txt += f"\n{url}\n"
                        md_txt += f"\n[{cited_text}]({url})\n\n"

    out_file = in_file.replace(".json", ".md")
    print(f'saving md {out_file}')
    with open(out_file, "w", encoding="utf-8") as out_fid:
        out_fid.write(md_txt)

    if not params.write_html:
        return

    # html_txt = markdown2.markdown(md_txt)
    html_body = cmarkgfm.github_flavored_markdown_to_html(
        md_txt,
        options=Options.CMARK_OPT_UNSAFE,
        # options=Options.CMARK_OPT_UNSAFE | Options.CMARK_OPT_HARDBREAKS,
    )
    html_txt = f"""<!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.5.1/github-markdown.min
    .css">
    <style>
      .markdown-body {{ max-width: 980px; margin: 0 auto; padding: 45px; }}
    </style>
    </head>
    <body>
    <article class="markdown-body">
    {html_body}
    </article>
    </body>
    </html>"""
    out_html = in_file.replace(".json", ".html")
    print(f'saving html {out_html}')
    with open(out_html, "w", encoding="utf-8") as out_fid:
        out_fid.write(html_txt)


if __name__ == '__main__':
    main()
