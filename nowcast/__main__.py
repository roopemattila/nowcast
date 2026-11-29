"""Run the whole pipeline: python -m nowcast"""
from . import analysis, features, fetch_fingrid, fetch_fmi, fetch_price, fetch_statfin, fetch_usergroup, model, price_effect, report, usergroup

if __name__ == "__main__":
    fetch_statfin.main()
    fetch_fmi.main()
    fetch_fingrid.main()
    fetch_price.main()
    fetch_usergroup.main()
    analysis.main()
    features.main()
    price_effect.main()
    usergroup.main()
    model.main()
    report.main()
