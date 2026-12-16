# Google API Discovery documents

`gmail.v1.json.gz` and `calendar.v3.json.gz` are Google's published API Discovery documents for Gmail API v1
(revision 20261005) and Google Calendar API v3 (revision 20261030), gzipped. They were taken unchanged from the
copies bundled with `google-api-python-client` 2.202.0 (Apache License 2.0).

The fake world serves them at Google's discovery URLs
(`https://www.googleapis.com/discovery/v1/apis/<service>/<version>/rest` and `https://<service>.googleapis.com/$discovery/rest`),
so clients that build their requests from discovery at run time, such as the `gws` command-line tool, work against
the world unchanged. Methods the world doesn't implement answer with Google's 404 error format.
