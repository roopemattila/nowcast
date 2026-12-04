// Redirects the old address nowcast.mtla.fi to mtla.fi/nowcast/. The page now
// lives there: the mtla.fi Worker passes /nowcast/* to this Worker through a
// service binding, with the host mtla.fi, so those requests are served as
// static assets from docs/ and never redirect.
const OLD_HOST = "nowcast.mtla.fi";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === OLD_HOST) {
      return Response.redirect(`https://mtla.fi/nowcast${url.pathname}${url.search}`, 301);
    }
    return env.ASSETS.fetch(request);
  },
};
