async function readArticleFile(file) {
  if (!/\.(txt|md|json)$/i.test(file.name)) throw Error('请选择 TXT、Markdown 或 JSON 文件');
  if (file.size > 6 * 1024 * 1024) throw Error('文件超过 6 MB，请分卷上传');
  const bytes = new Uint8Array(await file.arrayBuffer());
  let content;
  if (bytes[0] === 255 && bytes[1] === 254) content = new TextDecoder('utf-16le',{fatal:true}).decode(bytes);
  else if (bytes[0] === 254 && bytes[1] === 255) content = new TextDecoder('utf-16be',{fatal:true}).decode(bytes);
  else {
    try { content = new TextDecoder('utf-8',{fatal:true}).decode(bytes); }
    catch { content = new TextDecoder('gb18030',{fatal:true}).decode(bytes); }
  }
  if (content.includes('\0')) throw Error('文件中含有二进制数据，请选择文本文件');
  return {kind:'upload', filename:file.name, content};
}
